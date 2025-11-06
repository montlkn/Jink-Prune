import logging
import pandas as pd
import geopandas as gpd
from sklearn.preprocessing import StandardScaler
from typing import Dict, List
import numpy as np
import re

logger = logging.getLogger(__name__)

def calculate_visual_impact(gdf: gpd.GeoDataFrame, config: dict) -> gpd.GeoDataFrame:
    """Calculate visual impact based on era-adjusted height, style, and type."""
    multipliers = config['scoring_multipliers']
    
    gdf['era_height_score'] = gdf['NumFloors_z_decade'].clip(0, multipliers['era_height_clip_max'])
    gdf['style_impact'] = gdf['build_year_z_style_family'].clip(0, multipliers['style_impact_clip_max'])
    
    style_counts = gdf['style_prim'].value_counts()
    gdf['style_rarity'] = gdf['style_prim'].map(lambda x: np.log(len(gdf) / style_counts.get(x, 1)) if x != 'unknown' else 0)
    gdf['style_significance'] = gdf['style_rarity'] * multipliers['style_significance_multiplier']
    gdf['style_significance'] = gdf['style_significance'].clip(0, multipliers['style_significance_clip_max'])
    
    type_counts = gdf['build_type'].value_counts()
    gdf['type_prominence'] = gdf['build_type'].map(
        lambda x: np.log(len(gdf) / type_counts.get(x, 1)) if x != 'unknown' else 0
    )
    
    gdf['visual_impact'] = gdf['era_height_score'] * gdf['style_impact'] * gdf['type_prominence']
    return gdf

def calculate_accessibility(gdf: gpd.GeoDataFrame, config: dict) -> gpd.GeoDataFrame:
    multipliers = config['scoring_multipliers']
    
    gdf['corner_score'] = gdf['corner_building'] * multipliers['corner_building']
    
    street_pattern = r'(\w+\s+(?:street|avenue|boulevard|road|place))'
    street_names = gdf['des_addres'].str.extract(street_pattern, flags=re.IGNORECASE)[0]
    street_counts = street_names.value_counts()
    gdf['street_rarity'] = street_names.map(
        lambda x: np.log(len(gdf) / street_counts.get(x, 1)) if pd.notna(x) else 0
    )
    gdf['street_score'] = gdf['street_rarity'].clip(0, multipliers['street_score_clip_max'])
    
    type_counts = gdf['build_type'].value_counts()
    gdf['type_rarity'] = gdf['build_type'].map(lambda x: np.log(len(gdf) / type_counts.get(x, 1)) if x != 'unknown' else 0)
    gdf['access_score'] = gdf['type_rarity'].clip(0, multipliers['access_score_clip_max'])
    
    gdf['ped_traffic_score'] = gdf['ped_traffic_norm'] * multipliers['pedestrian_traffic']
    gdf['accessibility'] = gdf['corner_score'] + gdf['street_score'] + gdf['access_score'] + gdf['ped_traffic_score']
    return gdf

def calculate_storytelling(gdf: gpd.GeoDataFrame, config: dict) -> gpd.GeoDataFrame:
    """Score narrative potential based on era rarity."""
    multipliers = config['scoring_multipliers']
    
    decade_counts = gdf['decade'].value_counts()
    gdf['era_rarity'] = gdf['decade'].map(lambda x: np.log(len(gdf) / decade_counts.get(x, 1)))
    gdf['temporal_base'] = gdf['era_rarity'] * multipliers['temporal_rarity']
    
    gdf['age'] = 2025 - gdf['build_year']
    gdf['temporal_significance'] = gdf['temporal_base'] * (1 + np.log1p(gdf['age']) * multipliers['age_log'])
    gdf['storytelling'] = np.abs(gdf['build_year_z_decade'])
    return gdf

def calculate_architectural_merit(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Combine architect and material scores."""
    gdf['material_significance'] = gdf['material_score'] + gdf['material_rarity']
    gdf['architectural_merit'] = gdf['architect_score'] + gdf['material_significance'] + gdf['style_significance']
    return gdf

def apply_era_balancing(gdf: gpd.GeoDataFrame, config: dict) -> gpd.GeoDataFrame:
    """Penalize overrepresented decades to improve diversity."""
    if not config.get('era_balancing', {}).get('enabled', False):
        gdf['era_balance_multiplier'] = 1.0
        return gdf
    
    target_per_decade = config['era_balancing']['target_buildings_per_decade']
    penalty_strength = config['era_balancing']['penalty_strength']
    
    decade_counts = gdf['decade'].value_counts()
    
    def get_era_multiplier(decade):
        count = decade_counts.get(decade, 1)
        if count <= target_per_decade:
            return 1.0
        
        over_ratio = count / target_per_decade
        penalty = 1.0 - (penalty_strength * np.log1p(over_ratio - 1))
        return max(penalty, 0.5)
    
    gdf['era_balance_multiplier'] = gdf['decade'].apply(get_era_multiplier)
    
    logger.info(f"Era balancing applied:")
    for decade in sorted(decade_counts.index):
        count = decade_counts[decade]
        mult = get_era_multiplier(decade)
        if mult < 1.0:
            logger.info(f"  {decade}s: {count} buildings, {mult:.2f}x multiplier")
    
    return gdf

def apply_building_type_adjustments(gdf: gpd.GeoDataFrame, config: dict) -> gpd.GeoDataFrame:
    """Apply penalties/bonuses based on building type."""
    adjustments = config.get('building_type_adjustments', {})
    penalties = adjustments.get('penalties', {})
    bonuses = adjustments.get('bonuses', {})
    
    gdf['type_multiplier'] = 1.0
    
    for building_type, penalty in penalties.items():
        mask = gdf['build_type'].str.contains(building_type, case=False, na=False)
        gdf.loc[mask, 'type_multiplier'] *= penalty
        if mask.sum() > 0:
            logger.info(f"Applied {penalty:.2f}x penalty to {mask.sum()} {building_type} buildings")
    
    for building_type, bonus in bonuses.items():
        mask = gdf['build_type'].str.contains(building_type, case=False, na=False)
        gdf.loc[mask, 'type_multiplier'] *= bonus
        if mask.sum() > 0:
            logger.info(f"Applied {bonus:.2f}x bonus to {mask.sum()} {building_type} buildings")
    
    return gdf

def apply_data_quality_penalty(gdf: gpd.GeoDataFrame, iconic_mask: pd.Series, config: dict) -> pd.Series:
    """Apply penalties for incomplete/poor quality data."""
    weights = config['data_quality']['completeness_weights']
    threshold = config['data_quality']['completeness_threshold']
    penalty = config['data_quality']['low_completeness_penalty']
    
    completeness_score = 0
    
    if 'missing_address' in gdf.columns:
        has_address = (~gdf['missing_address']).astype(float) * weights['address']
    else:
        has_address = (gdf['des_addres'].notna() & 
                       (gdf['des_addres'] != '0') & 
                       (gdf['des_addres'].str.strip() != '')).astype(float) * weights['address']
    
    if 'missing_architect' in gdf.columns:
        has_architect = (~gdf['missing_architect']).astype(float) * weights['architect']
    else:
        has_architect = (gdf['arch_build'].notna() & 
                         (gdf['arch_build'] != 'not determined') & 
                         (gdf['arch_build'].str.strip() != '')).astype(float) * weights['architect']
    
    if 'missing_style' in gdf.columns:
        has_style = (~gdf['missing_style']).astype(float) * weights['style']
    else:
        has_style = (gdf['style_prim'].notna() & 
                     (gdf['style_prim'] != 'not determined') & 
                     (gdf['style_prim'].str.strip() != '')).astype(float) * weights['style']
    
    if 'build_nme' in gdf.columns:
        has_name = (gdf['build_nme'].notna() & 
                    (gdf['build_nme'] != '0') & 
                    (gdf['build_nme'].str.strip() != '')).astype(float) * weights['name']
    else:
        has_name = 0
    
    completeness_score = has_address + has_architect + has_style + has_name
    
    completeness_multiplier = 0.2 + 0.8 * completeness_score
    
    gdf.loc[(completeness_score < threshold) & (~iconic_mask), 'rule_score'] *= penalty
    
    logger.info(f"Data quality - Mean completeness: {completeness_score.mean():.3f}")
    logger.info(f"Buildings with <{threshold*100}% completeness: {(completeness_score < threshold).sum()}")
    
    return completeness_multiplier

def normalize_and_combine(gdf: gpd.GeoDataFrame, weights: Dict[str, float], config: dict) -> gpd.GeoDataFrame:
    """Normalize scores and compute weighted sum."""
    components = ['visual_impact', 'contextual_surprise', 'architectural_merit', 'accessibility', 'storytelling']
    
    scaler = StandardScaler()
    norm_config = config['score_normalization']
    
    for comp in components:
        if comp in gdf.columns and gdf[comp].std() > 1e-8:
            standardized = scaler.fit_transform(gdf[[comp]])
            gdf[f'{comp}_norm'] = np.clip((standardized + norm_config['standardization_shift']) * norm_config['standardization_scale'], 0, 100)
        else:
            gdf[f'{comp}_norm'] = 50
            logger.warning(f"Low variance in {comp}; using neutral score.")
    
    gdf['rule_score'] = np.zeros(len(gdf))
    for comp in components:
        weight = weights.get(comp, 0)
        if f'{comp}_norm' in gdf.columns:
            gdf['rule_score'] += gdf[f'{comp}_norm'] * weight
    
    np.random.seed(norm_config['random_seed'])
    noise = np.random.normal(0, norm_config['noise_stddev'], len(gdf))
    gdf['rule_score'] += noise
    
    logger.info(f"Rule score range after normalization: {gdf['rule_score'].min():.3f} - {gdf['rule_score'].max():.3f}")
    logger.info(f"Unique rule scores: {gdf['rule_score'].nunique()} / {len(gdf)}")
    
    return gdf
    
def main_scorer(gdf: gpd.GeoDataFrame, config: Dict) -> gpd.GeoDataFrame:
    """Compute all rule-based scores and combine."""
    weights = config.get('weights', {
        'visual_impact': 0.3, 'contextual_surprise': 0.3, 'architectural_merit': 0.2,
        'accessibility': 0.1, 'storytelling': 0.1
    })
    
    iconic_list = config.get('iconic_buildings', {}).get('list', [])
    
    iconic_mask = (
        gdf['build_nme'].str.contains('|'.join(iconic_list), case=False, na=False) |
        gdf['des_addres'].str.contains('|'.join(iconic_list), case=False, na=False)
    )
    
    # Calculate base scoring components
    gdf = calculate_visual_impact(gdf, config)
    gdf = calculate_accessibility(gdf, config)
    gdf = calculate_storytelling(gdf, config)
    gdf = calculate_architectural_merit(gdf)
    
    # Apply era balancing and building type adjustments BEFORE normalization
    gdf = apply_era_balancing(gdf, config)
    gdf = apply_building_type_adjustments(gdf, config)
    
    # Normalize and combine
    gdf = normalize_and_combine(gdf, weights, config)
    
    # Apply era and type multipliers to final rule score
    if 'era_balance_multiplier' in gdf.columns:
        gdf['rule_score'] *= gdf['era_balance_multiplier']
    if 'type_multiplier' in gdf.columns:
        gdf['rule_score'] *= gdf['type_multiplier']
    
    # Apply data quality penalty
    completeness_multiplier = apply_data_quality_penalty(gdf, iconic_mask, config)
    gdf['rule_score'] *= completeness_multiplier
    
    # Apply row house penalty (keeping this for backwards compatibility)
    row_house_penalty = config['scoring_multipliers'].get('row_house_penalty', 0.92)
    row_house_mask = gdf['build_type'].str.contains('row house', case=False, na=False) & ~iconic_mask
    gdf.loc[row_house_mask, 'rule_score'] *= row_house_penalty
    
    # Minimal iconic building boost (if any)
    boost_points = config.get('iconic_buildings', {}).get('boost_points', 0)
    if boost_points > 0 and len(iconic_list) > 0:
        gdf.loc[iconic_mask, 'rule_score'] += boost_points
        logger.info(f"Applied {boost_points} point boost to {iconic_mask.sum()} iconic buildings")
    
    logger.info("Rule-based scoring complete.")
    return gdf
