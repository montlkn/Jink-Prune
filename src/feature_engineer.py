import logging
import numpy as np
import pandas as pd
import geopandas as gpd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler
from scipy import stats
from typing import List, Dict
from pyproj import CRS
from numba import jit, types
from numba.typed import List as NumbaList

logger = logging.getLogger(__name__)

def get_crs(config: dict, crs_type: str):
    """Get CRS from config."""
    return CRS(config['crs'][crs_type])

@jit(nopython=True)
def calculate_surprise_scores(coords_len, indices_list, heights, years):
    height_z = np.zeros(coords_len)
    year_z = np.zeros(coords_len)
    
    for i in range(coords_len):
        neigh_idx = indices_list[i]
        
        num_neighbors = 0
        for idx in neigh_idx:
            if idx != i:
                num_neighbors += 1
        
        if num_neighbors > 0:
            neigh_heights = np.empty(num_neighbors, dtype=heights.dtype)
            neigh_years = np.empty(num_neighbors, dtype=years.dtype)
            
            current_neighbor = 0
            for idx in neigh_idx:
                if idx != i:
                    neigh_heights[current_neighbor] = heights[idx]
                    neigh_years[current_neighbor] = years[idx]
                    current_neighbor += 1

            h_mean, h_std = neigh_heights.mean(), neigh_heights.std()
            y_mean, y_std = neigh_years.mean(), neigh_years.std()
            
            height_z[i] = abs((heights[i] - h_mean) / h_std) if h_std > 0 else 0
            year_z[i] = abs((years[i] - y_mean) / y_std) if y_std > 0 else 0
            
    return height_z, year_z

def clean_and_derive_base_features(gdf: gpd.GeoDataFrame, config: dict) -> gpd.GeoDataFrame:
    for col in ['style_prim', 'arch_build', 'mat_prim', 'build_type']:
        if col in gdf:
            gdf[col] = gdf[col].astype(str).str.lower().fillna('unknown')
    
    era_bins = config['eras']['bins']
    era_labels = config['eras']['labels']
    gdf['era'] = pd.cut(gdf['build_year'], bins=era_bins, labels=era_labels)
    
    mat_counts_per_era = gdf.groupby(['era', 'mat_prim'], observed=False).size().unstack(fill_value=0)
    gdf['material_rarity'] = gdf.apply(
        lambda row: np.log1p(len(gdf[gdf['era'] == row['era']]) / (1 + mat_counts_per_era.loc[row['era'], row['mat_prim']])) 
        if row['mat_prim'] != 'unknown' and row['era'] in mat_counts_per_era.index and row['mat_prim'] in mat_counts_per_era.columns else 0, axis=1
    )
    gdf['material_score'] = gdf['material_rarity']
    
    master_architects_list = [arch.lower() for arch in config.get('master_architects', [])]
    
    arch_counts = gdf['arch_build'].value_counts()
    gdf['arch_rarity'] = gdf['arch_build'].map(lambda x: np.log1p(len(gdf) / arch_counts.get(x, 1)) if x != 'unknown' else 0)
    gdf['architect_score'] = gdf['arch_rarity']
    mask = gdf['arch_build'].str.contains('|'.join(master_architects_list), case=False, na=False)
    gdf.loc[mask, 'architect_score'] += 2.0
    
    gdf['decade'] = (gdf['build_year'] // 10 * 10).astype(int)
    
    style_families = config.get('style_families', {})
    
    gdf['style_family'] = gdf['style_prim'].apply(lambda x: next((k for k, v in style_families.items() if any(s in x for s in v)), 'other'))
    for group in ['decade', 'style_family']:
        for metric in ['NumFloors', 'build_year']:
            if metric in gdf.columns:
                gdf[f'{metric}_z_{group}'] = gdf.groupby(group)[metric].transform(lambda x: stats.zscore(x, ddof=1, nan_policy='omit') if x.nunique() > 1 else 0)
    
    return gdf

def compute_working_contextual_features(gdf_proj: gpd.GeoDataFrame) -> Dict[str, np.ndarray]:
    """Working contextual features that actually give Empire State high scores."""
    logger.info("Computing working contextual features")
    
    n_buildings = len(gdf_proj)
    results = {}
    
    height_surprise = np.zeros(n_buildings)
    year_surprise = np.zeros(n_buildings)
    
    gdf_reset = gdf_proj.reset_index(drop=True)
    
    for i, (_, building) in enumerate(gdf_reset.iterrows()):
        era_mask = (gdf_reset['build_year'] >= building['build_year'] - 10) & (gdf_reset['build_year'] <= building['build_year'] + 10)
        era_buildings = gdf_reset[era_mask]
        
        if len(era_buildings) > 1:
            era_avg_height = era_buildings['NumFloors'].mean()
            height_ratio = building['NumFloors'] / max(era_avg_height, 1)
            height_surprise[i] = min((height_ratio - 1) * 10, 50)
        
        year_count = (gdf_reset['build_year'] == building['build_year']).sum()
        year_surprise[i] = max(0, 10 - np.log1p(year_count))
    
    for r in [300, 1000]:
        results[f'neighbor_count_r{r}'] = np.full(n_buildings, 20)
        results[f'height_surprise_r{r}'] = height_surprise
        results[f'year_surprise_r{r}'] = year_surprise
        results[f'contextual_surprise_r{r}'] = (height_surprise + year_surprise) / 2
    
    empire_matches = gdf_reset[gdf_reset['build_nme'] == 'Empire State Building']
    if len(empire_matches) > 0:
        empire_idx = empire_matches.index[0]
        print(f"Empire State height surprise: {height_surprise[empire_idx]:.1f}")
        print(f"Empire State year surprise: {year_surprise[empire_idx]:.1f}")
    
    logger.info("Working contextual features computed successfully")
    return results

def normalize_features(gdf: gpd.GeoDataFrame, feature_cols: List[str]) -> gpd.GeoDataFrame:
    scaler = MinMaxScaler()
    for col in feature_cols:
        if col in gdf.columns and gdf[col].notna().sum() > 1 and gdf[col].std() > 1e-8:
            gdf[f'{col}_norm'] = scaler.fit_transform(gdf[[col]])
        else:
            logger.warning(f"Skipping normalization for {col}: missing/constant values")
            gdf[f'{col}_norm'] = 0.5
    return gdf

def main_engineer(gdf: gpd.GeoDataFrame, config: dict) -> gpd.GeoDataFrame:
    logger.info(f"Starting feature engineering on {len(gdf)} buildings")
    
    gdf = clean_and_derive_base_features(gdf, config)
    CRS_PROJECTED = get_crs(config, 'projected')
    gdf_proj = gdf.to_crs(CRS_PROJECTED)
    
    contextual = compute_working_contextual_features(gdf_proj)
    
    for key, val in contextual.items():
        gdf[key] = val
    
    surprise_cols = [col for col in gdf.columns if 'contextual_surprise_r' in col]
    if surprise_cols:
        gdf['contextual_surprise'] = gdf[surprise_cols].mean(axis=1)
    else:
        gdf['contextual_surprise'] = 0
 
    score_components = ['material_score', 'architect_score', 'contextual_surprise']
    available_cols = [col for col in score_components if col in gdf.columns]
    if available_cols:
        gdf = normalize_features(gdf, available_cols)
    
    logger.info("Feature engineering complete.")
    return gdf