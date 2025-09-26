import logging
import pandas as pd
import geopandas as gpd
from sklearn.preprocessing import MinMaxScaler
from typing import Dict, List
import numpy as np

logger = logging.getLogger(__name__)

def calculate_visual_impact(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Calculate visual impact based on era-adjusted height, style, and type."""
    gdf['era_height_score'] = gdf['NumFloors_z_decade'].clip(0, 7)
    gdf['style_impact'] = gdf['build_year_z_style_family'].clip(0, 3.5)
    
    style_multipliers = {
        'art deco': 2.5, 'international': 3.0, 'modernist': 3.0, 'beaux-arts': 2.8, 
        'chicago school': 2.8, 'gothic revival': 2.3, 'neoclassical': 2.0, 
        'classical': 1.8, 'renaissance': 1.6, 'colonial': 1.3
    }
    gdf['style_significance'] = 1.0
    for style_key, mult in style_multipliers.items():
        mask = gdf['style_prim'].str.contains(style_key, case=False, na=False)
        gdf.loc[mask, 'style_significance'] = np.maximum(gdf.loc[mask, 'style_significance'], mult)
    style_counts = gdf['style_prim'].value_counts()
    gdf['style_rarity'] = gdf['style_prim'].map(
        lambda x: np.log(len(gdf) / style_counts.get(x, 1)) * 0.3 if x != 'unknown' else 0
    )
    gdf['style_significance'] += gdf['style_rarity']
    gdf['style_significance'] = gdf['style_significance'].clip(0, 15)
    
    type_counts = gdf['build_type'].value_counts()
    gdf['type_prominence'] = gdf['build_type'].map(
        lambda x: np.log(len(gdf) / type_counts.get(x, 1)) if x != 'unknown' else 0
    )
    
    gdf['visual_impact'] = gdf['era_height_score'] * gdf['style_impact'] * gdf['type_prominence']
    return gdf

def calculate_accessibility(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    gdf['corner_score'] = gdf['corner_building'] * 4
    major_streets = ['broadway', 'park avenue', 'fifth avenue', 'madison avenue', 'lexington avenue']
    gdf['street_score'] = 0
    for street in major_streets:
        mask = gdf['des_addres'].str.lower().str.contains(street, na=False)
        gdf.loc[mask, 'street_score'] = 3
    
    public_types = {'church': 4, 'library': 4, 'museum': 3, 'theater': 3, 'bank': 2}
    gdf['access_score'] = 0
    for btype, score in public_types.items():
        mask = gdf['build_type'].str.lower().str.contains(btype, na=False)
        gdf.loc[mask, 'access_score'] = score
    
    gdf['ped_traffic_score'] = gdf['ped_traffic_norm'] * 0.1  # 10% weight
    gdf['accessibility'] = gdf['corner_score'] + gdf['street_score'] + gdf['access_score'] + gdf['ped_traffic_score']
    return gdf

def calculate_storytelling(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Score narrative potential based on era and landmark status."""
    conditions = [
        (gdf['build_year'] < 1850),
        (gdf['build_year'] < 1900),
        (gdf['build_year'] < 1930),
        (gdf['build_year'] < 1950),
        (gdf['build_year'] < 1980),
        (gdf['build_year'] >= 1980)
    ]
    values = [10, 8, 12, 15, 6, 3]
    gdf['temporal_base'] = np.select(conditions, values, default=1)
    gdf['age'] = 2025 - gdf['build_year']
    gdf['temporal_significance'] = gdf['temporal_base'] * (1 + np.log1p(gdf['age']) * 0.05)
    gdf['storytelling'] = np.abs(gdf['build_year_z_decade']) * (gdf['is_individual_landmark'] + gdf['is_historic_district'])
    return gdf

def calculate_architectural_merit(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Combine architect and material scores."""
    gdf['material_significance'] = gdf['material_score'] + gdf['material_rarity']
    gdf['architectural_merit'] = gdf['architect_score'] + gdf['material_significance'] + gdf['style_significance']
    return gdf

def apply_data_quality_penalty(gdf: gpd.GeoDataFrame, iconic_mask: pd.Series) -> pd.Series:
    """Apply penalties for incomplete/poor quality data."""
    
    # Calculate data completeness (0-1 scale)
    completeness_score = 0
    
    # Address completeness (40% weight - critical)
    has_address = (gdf['des_addres'].notna() & 
                   (gdf['des_addres'] != '0') & 
                   (gdf['des_addres'].str.strip() != '')).astype(float) * 0.4
    
    # Architect completeness (20% weight) 
    has_architect = (gdf['arch_build'].notna() & 
                     (gdf['arch_build'] != 'not determined') & 
                     (gdf['arch_build'].str.strip() != '')).astype(float) * 0.2
    
    # Style completeness (20% weight)
    has_style = (gdf['style_prim'].notna() & 
                 (gdf['style_prim'] != 'not determined') & 
                 (gdf['style_prim'].str.strip() != '')).astype(float) * 0.2
    
    # Building name completeness (20% weight)
    has_name = (gdf['build_nme'].notna() & 
                (gdf['build_nme'] != '0') & 
                (gdf['build_nme'].str.strip() != '')).astype(float) * 0.2
    
    completeness_score = has_address + has_architect + has_style + has_name
    
    # Apply completeness penalty: 20% minimum, scale up to 100%
    completeness_multiplier = 0.2 + 0.8 * completeness_score
    
    # Extra severe penalty for <50% completeness, unless iconic
    gdf.loc[(completeness_score < 0.5) & (~iconic_mask), 'rule_score'] *= 0.05
    
    logger.info(f"Data quality - Mean completeness: {completeness_score.mean():.3f}")
    logger.info(f"Buildings with <50% completeness: {(completeness_score < 0.5).sum()}")
    
    return completeness_multiplier

def normalize_and_combine(gdf: gpd.GeoDataFrame, weights: Dict[str, float]) -> gpd.GeoDataFrame:
    """Normalize scores and compute weighted sum."""
    components = ['visual_impact', 'contextual_surprise', 'architectural_merit', 'accessibility', 'storytelling']
    
    # Use wider range to prevent compression
    scaler = MinMaxScaler(feature_range=(0, 100))
    
    # Before combining, normalize each component:
    for comp in components:
        if comp in gdf.columns and gdf[comp].std() > 0:
            gdf[f'{comp}_norm'] = scaler.fit_transform(gdf[[comp]])
        else:
            gdf[f'{comp}_norm'] = 25  # Middle of 0-100 range
            logger.warning(f"Low variance in {comp}; using neutral score.")
    
    # Compute weighted combination
    gdf['rule_score'] = sum(gdf[f'{comp}_norm'] * weights.get(comp, 0) for comp in components)
    
    return gdf

def main_scorer(gdf: gpd.GeoDataFrame, config: Dict) -> gpd.GeoDataFrame:
    """Compute all rule-based scores and combine."""
    weights = config.get('weights', {
        'visual_impact': 0.3, 'contextual_surprise': 0.3, 'architectural_merit': 0.2,
        'accessibility': 0.1, 'storytelling': 0.1
    })
    
    # Define iconic_mask for penalty exemption
    iconic_list = [
        'Empire State Building', 'Chrysler Building', 'Woolworth Building', 'Flatiron Building',
        'Guggenheim Museum', 'Rockefeller Center', 'Statue of Liberty', 'Brooklyn Bridge',
        'Grand Central Terminal', 'One World Trade Center', "St. Patrick's Cathedral",
        'Seagram Building', 'Museum of Modern Art', 'Whitney Museum', 'Hearst Tower',
        'TWA Terminal', 'New York City Hall', 'Trinity Church', 'New York Public Library',
        'Summit One Vanderbilt', 'General Electric Building'
    ]
    iconic_mask = (
        gdf['build_nme'].str.contains('|'.join(iconic_list), case=False, na=False) |
        gdf['des_addres'].str.contains('|'.join(iconic_list), case=False, na=False)
    )
    
    gdf = calculate_visual_impact(gdf)
    gdf = calculate_accessibility(gdf)
    gdf = calculate_storytelling(gdf)
    gdf = calculate_architectural_merit(gdf)
    gdf = normalize_and_combine(gdf, weights)
    
    # Apply data quality penalties with iconic_mask
    completeness_multiplier = apply_data_quality_penalty(gdf, iconic_mask)
    gdf['rule_score'] *= completeness_multiplier
    
    # Row house penalty, exempting iconic buildings
    row_house_mask = gdf['build_type'].str.contains('row house', case=False, na=False) & ~iconic_mask
    gdf.loc[row_house_mask, 'rule_score'] *= 0.92  # 8% reduction
    
    logger.info("Rule-based scoring complete.")
    return gdf