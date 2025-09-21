# src/feature_engineer.py
"""
Feature engineering for landmark data: temporal, morphological, contextual, etc.
Vectorized where possible for efficiency on 36k+ rows.
"""

import logging
import numpy as np
import pandas as pd
import geopandas as gpd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler
from typing import List, Dict

logger = logging.getLogger(__name__)

from pyproj import CRS
CRS_PROJECTED = CRS('EPSG:2263')

def clean_and_derive_base_features(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Clean strings and derive basic flags/scores."""
    # Lowercase for matching
    for col in ['style_prim', 'arch_build', 'mat_prim', 'build_type']:
        if col in gdf:
            gdf[col] = gdf[col].astype(str).str.lower().fillna('unknown')
    
    # Era bins (categorical feature)
    era_bins = [0, 1850, 1900, 1930, 1950, 1980, np.inf]
    era_labels = ['pre-1850', '1850-1900', '1900-1930', '1930-1950', '1950-1980', 'post-1980']
    gdf['era'] = pd.cut(gdf['build_year'], bins=era_bins, labels=era_labels)
    
    # Material innovation (dict-based score)
    material_innovations = {
        'steel': 3.0, 'cast iron': 2.8, 'reinforced concrete': 2.5, 'curtain wall': 2.5, 
        'terra cotta': 2.0, 'limestone': 1.5, 'granite': 1.2
    }
    gdf['material_score'] = 0.0
    for mat, score in material_innovations.items():
        mask = gdf['mat_prim'].str.contains(mat, na=False)
        gdf.loc[mask, 'material_score'] = np.maximum(gdf.loc[mask, 'material_score'], score)
    
    # Architect mastery (rarity + known list)
    master_architects = {  # From your scripts
        'william van alen': 8.0, 'shreve lamb harmon': 8.0, 'shreve, lamb & harmon': 8.0,
        # ... (add full list)
    }
    gdf['architect_score'] = 0.0
    for arch, score in master_architects.items():
        mask = gdf['arch_build'].str.contains(arch, na=False)
        gdf.loc[mask, 'architect_score'] = score
    # Rarity bonus
    arch_counts = gdf['arch_build'].value_counts()
    gdf['arch_rarity'] = gdf['arch_build'].map(lambda x: np.log(len(gdf) / arch_counts.get(x, 1)) if x != 'unknown' else 0)
    
    return gdf

def compute_contextual_features(gdf_proj: gpd.GeoDataFrame, radii: List[int] = [30, 300, 1000]) -> Dict[str, np.ndarray]:
    """Vectorized neighbor stats at multiple scales."""
    scale_factor = 3.28084 if '2263' in gdf_proj.crs.to_string() else 1
    radii = [r * scale_factor for r in radii]
    
    # Use centroids for Point coordinates
    centroids = gdf_proj.geometry.centroid
    coords = np.column_stack((centroids.x, centroids.y))
    results = {}
    
    # Rest of function remains the same...
    
    for r in radii:
        nbrs = NearestNeighbors(radius=r).fit(coords)
        distances, indices = nbrs.radius_neighbors(coords)
        
        # Neighbor count (exclude self)
        results[f'neighbor_count_r{r}'] = np.array([len(idx) - 1 for idx in indices])
        
        # Z-scores for height and year (surprise)
        heights = gdf_proj['NumFloors'].fillna(5).values
        years = gdf_proj['build_year'].values
        height_z = np.zeros(len(gdf_proj))
        year_z = np.zeros(len(gdf_proj))
        
        for i, neigh_idx in enumerate(indices):
            if len(neigh_idx) > 1:  # Exclude self
                neigh_heights = heights[neigh_idx[neigh_idx != i]]
                neigh_years = years[neigh_idx[neigh_idx != i]]
                if len(neigh_heights) > 0:
                    h_mean, h_std = neigh_heights.mean(), neigh_heights.std()
                    y_mean, y_std = neigh_years.mean(), neigh_years.std()
                    height_z[i] = abs((heights[i] - h_mean) / h_std) if h_std > 0 else 0
                    year_z[i] = abs((years[i] - y_mean) / y_std) if y_std > 0 else 0
        
        results[f'height_surprise_r{r}'] = height_z
        results[f'year_surprise_r{r}'] = year_z
    
    return results

def normalize_features(gdf: gpd.GeoDataFrame, feature_cols: List[str]) -> gpd.GeoDataFrame:
    """Apply MinMax normalization to specified features with existence checks."""
    scaler = MinMaxScaler()
    for col in feature_cols:
        if col in gdf.columns and len(gdf[col].dropna()) > 0 and gdf[col].std() > 1e-8:
            gdf[f'{col}_norm'] = scaler.fit_transform(gdf[[col]])
        else:
            logger.warning(f"Skipping normalization for {col}: missing/constant values")
    return gdf

def main_engineer(gdf: gpd.GeoDataFrame, radii: List[int] = [30, 300, 1000]) -> gpd.GeoDataFrame:
    gdf = clean_and_derive_base_features(gdf)
    gdf_proj = gdf.to_crs(CRS_PROJECTED)
    contextual = compute_contextual_features(gdf_proj, radii)
    for key, val in contextual.items():
        gdf[key] = val
    
    # Check which columns exist before normalizing
    available_cols = [col for col in ['material_score', 'architect_score', 'contextual_surprise'] 
                     if col in gdf.columns]
    
    if available_cols:
        gdf = normalize_features(gdf, available_cols)
    
    logger.info("Feature engineering complete.")
    return gdf

# Example usage: engineered_gdf = main_engineer(loaded_gdf)