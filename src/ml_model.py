import logging
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from typing import Dict
import geopandas as gpd
import re 

logger = logging.getLogger(__name__)

def find_famous_empire_state(gdf):
    """Find the actual famous Empire State Building (not the bank)."""
    exact_match = gdf[gdf['build_nme'] == 'Empire State Building']
    if len(exact_match) > 0:
        return exact_match.iloc[0], exact_match.index[0]
    
    address_match = gdf[gdf['des_addres'].str.contains('350.*[Ff]ifth', case=False, na=False)]
    if len(address_match) > 0:
        return address_match.iloc[0], address_match.index[0]
    
    architect_year_match = gdf[
        (gdf['arch_build'].str.contains('Shreve.*Lamb.*Harmon', case=False, na=False)) &
        (gdf['build_year'] >= 1930) & (gdf['build_year'] <= 1932)
    ]
    if len(architect_year_match) > 0:
        return architect_year_match.iloc[0], architect_year_match.index[0]
    
    return None, None

def get_empire_state_mask(gdf):
    """Get mask for the famous Empire State Building (not the bank)."""
    building, idx = find_famous_empire_state(gdf)
    if building is not None:
        mask = gdf.index == idx
        return mask
    else:
        return gdf['build_nme'].str.contains('Empire State Building$', case=False, na=False)

def create_ml_features(gdf: gpd.GeoDataFrame) -> pd.DataFrame:
    """Prepare features for ML training."""
    feature_cols = [
        'NumFloors', 'popularity', 'material_rarity', 'architect_score',
        'height_surprise_r300', 'year_surprise_r300', 'contextual_surprise', 'is_historic_district', 
        'build_year', 'NumFloors_z_decade', 'build_year_z_style_family'
    ]
    features = gdf[[col for col in feature_cols if col in gdf.columns]].fillna(0)
    
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)
    return pd.DataFrame(features_scaled, columns=features.columns, index=gdf.index)

def create_contextual_target(gdf: gpd.GeoDataFrame, config: dict) -> np.ndarray:
    """Create target for ML training with config-based weights."""
    target = np.zeros(len(gdf))
    gdf_reset = gdf.reset_index(drop=True)
    
    civic_types = config.get('building_types', {}).get('civic', [])
    target_weights = config.get('ml', {}).get('target_weights', {})
    
    for pos, (_, building) in enumerate(gdf_reset.iterrows()):
        era_mask = (gdf_reset['build_year'] >= building['build_year'] - 10) & (gdf_reset['build_year'] <= building['build_year'] + 10)
        era_buildings = gdf_reset[era_mask]
        if len(era_buildings) > 1:
            height_percentile = (era_buildings['NumFloors'] < building['NumFloors']).mean()
            
            is_civic = any(civic_type in str(building['build_type']).lower() for civic_type in civic_types)
            
            height_weight = target_weights.get('height_percentile_civic', 20) if is_civic else target_weights.get('height_percentile', 40)
            
            target[pos] += height_percentile * height_weight
    
    target += gdf_reset['popularity'] * target_weights.get('popularity', 10)
    
    if 'material_rarity' in gdf_reset.columns:
        target += np.clip(gdf_reset['material_rarity'] * target_weights.get('material_rarity', 20), 0, 20)
    if 'architect_score' in gdf_reset.columns:
        target += np.clip(gdf_reset['architect_score'], 0, target_weights.get('architect_score', 10))
    target += np.clip(np.log1p(gdf_reset['NumFloors']) * target_weights.get('floor_log', 2), 0, 10)
    
    iconic_list = config.get('iconic_buildings', {}).get('list', [])
    iconic_mask = (
        gdf_reset['build_nme'].str.contains('|'.join(iconic_list), case=False, na=False) |
        gdf_reset['des_addres'].str.contains('|'.join(iconic_list), case=False, na=False)
    )
    target[iconic_mask] += config.get('iconic_buildings', {}).get('ml_boost', 10)
    
    return target

def quick_fix_complexes(gdf, config):
    """Smart complex detection - addresses first, then names."""
    import re
    
    gdf['is_complex_representative'] = True
    gdf['complex_size'] = 1
    gdf['complex_id'] = range(len(gdf))
    
    complexes_found = 0
    params = config['complex_detection']
    
    print("=== ADDRESS-BASED COMPLEX DETECTION ===")
    
    gdf['street_name'] = gdf['des_addres'].str.extract(r'\d+(?:-\d+)?\s+(.+?)(?:,|$)', expand=False)
    gdf['address_number'] = gdf['des_addres'].str.extract(r'^(\d+)(?:-\d+)?', expand=False)
    
    for street in gdf['street_name'].dropna().unique():
        street_buildings = gdf[gdf['street_name'] == street].copy()
        
        if len(street_buildings) > 1:
            valid_addresses = []
            for idx, row in street_buildings.iterrows():
                try:
                    addr_num = int(row['address_number'])
                    valid_addresses.append((addr_num, idx))
                except (ValueError, TypeError):
                    continue
            
            if len(valid_addresses) > 1:
                valid_addresses.sort()
                
                clusters = []
                current_cluster = [valid_addresses[0]]
                
                for i in range(1, len(valid_addresses)):
                    addr_diff = valid_addresses[i][0] - valid_addresses[i-1][0]
                    if addr_diff <= params['address_proximity_threshold']:
                        current_cluster.append(valid_addresses[i])
                    else:
                        if len(current_cluster) > 1:
                            clusters.append(current_cluster)
                        current_cluster = [valid_addresses[i]]
                
                if len(current_cluster) > 1:
                    clusters.append(current_cluster)
                
                for cluster in clusters:
                    if len(cluster) > 1:
                        cluster_indices = [idx for _, idx in cluster]
                        cluster_data = gdf.loc[cluster_indices]
                        
                        year_span = cluster_data['build_year'].max() - cluster_data['build_year'].min()
                        same_architect = len(cluster_data['arch_build'].unique()) <= params['architect_uniqueness_threshold']
                        same_style = len(cluster_data['style_prim'].unique()) <= params['style_uniqueness_threshold']
                        
                        if year_span <= params['year_span_threshold'] or same_architect or same_style:
                            max_score = cluster_data['final_score'].max()
                            rep_idx = cluster_data['final_score'].idxmax()
                            
                            complex_id = f"ADDR_{street}_{min(addr for addr, _ in cluster)}"
                            gdf.loc[cluster_indices, 'final_score'] = max_score
                            gdf.loc[cluster_indices, 'complex_size'] = len(cluster_indices)
                            gdf.loc[cluster_indices, 'is_complex_representative'] = False
                            gdf.loc[cluster_indices, 'complex_id'] = complex_id
                            gdf.loc[rep_idx, 'is_complex_representative'] = True
                            
                            complexes_found += 1
                            addresses = [gdf.loc[idx, 'des_addres'] for idx in cluster_indices]
                            print(f"✓ Address complex: {len(cluster_indices)} buildings on {street}")
                            print(f"  Addresses: {', '.join(addresses[:3])}{'...' if len(addresses) > 3 else ''}")
    
    print(f"\n=== NAME-BASED COMPLEX DETECTION ===")
    
    unclustered = gdf[gdf['complex_size'] == 1].copy()
    
    colon_buildings = unclustered[unclustered['build_nme'].str.contains(':', na=False)]
    if len(colon_buildings) > 0:
        colon_buildings['name_prefix'] = colon_buildings['build_nme'].str.split(':').str[0].str.strip()
        
        for prefix in colon_buildings['name_prefix'].unique():
            prefix_buildings = colon_buildings[colon_buildings['name_prefix'] == prefix]
            if len(prefix_buildings) > 1:
                indices = prefix_buildings.index.tolist()
                max_score = gdf.loc[indices, 'final_score'].max()
                rep_idx = gdf.loc[indices, 'final_score'].idxmax()
                
                complex_id = f"NAME_{prefix}"
                gdf.loc[indices, 'final_score'] = max_score
                gdf.loc[indices, 'complex_size'] = len(indices)
                gdf.loc[indices, 'is_complex_representative'] = False
                gdf.loc[indices, 'complex_id'] = complex_id
                gdf.loc[rep_idx, 'is_complex_representative'] = True
                
                complexes_found += 1
                print(f"✓ Name complex: {len(indices)} buildings - '{prefix}'")
    
    gdf = gdf.drop(['street_name', 'address_number'], axis=1, errors='ignore')
    
    print(f"\nTotal complexes unified: {complexes_found}")
    buildings_in_complexes = len(gdf[gdf['complex_size'] > 1])
    print(f"Buildings in complexes: {buildings_in_complexes}")
    
    return gdf

def main_ml_model(gdf: gpd.GeoDataFrame, config: Dict) -> gpd.GeoDataFrame:
    """Train XGBoost model and combine with rule-based scores."""
    
    features = create_ml_features(gdf)
    target = create_contextual_target(gdf, config)
    
    ml_config = config.get('ml', {})
    model_params = {
        'n_estimators': ml_config.get('n_estimators', 100),
        'learning_rate': ml_config.get('learning_rate', 0.1),
        'max_depth': ml_config.get('max_depth', 5),
        'random_state': ml_config.get('random_seed', 42)
    }
    model = XGBRegressor(**model_params)
    model.fit(features, target)
    
    ml_scores = model.predict(features)
    
    if ml_scores.max() > ml_scores.min():
        score_min, score_max = ml_scores.min(), ml_scores.max()
        gdf['ml_score'] = ((ml_scores - score_min) / (score_max - score_min)) * 100
    else:
        gdf['ml_score'] = 50
    
    blend_weights = ml_config.get('blend_weights', {})
    ml_weight = blend_weights.get('ml_score', 0.75)
    rule_weight = blend_weights.get('rule_score', 0.25)
    
    if 'rule_score' in gdf.columns:
        gdf['final_score'] = ml_weight * gdf['ml_score'] + rule_weight * gdf['rule_score']
    else:
        gdf['final_score'] = gdf['ml_score']
    
    gdf = quick_fix_complexes(gdf, config)
    
    norm_config = config['score_normalization']
    np.random.seed(norm_config['random_seed'])
    gdf['final_score'] += np.random.normal(0, norm_config['noise_stddev'], len(gdf))
    gdf['final_score'] = np.clip(gdf['final_score'], 0, 100)

    if gdf['final_score'].std() > 0:
        current_min = gdf['final_score'].min()
        current_max = gdf['final_score'].max()
        current_range = current_max - current_min
    
        min_range = norm_config['min_score_range']
        if current_range < min_range:
            target_range = norm_config['target_score_range']
            gdf['final_score'] = ((gdf['final_score'] - current_min) / current_range) * target_range
            logger.info(f"Expanded score range from {current_range:.1f} to {target_range}")
    
    logger.info(f"ML scoring complete. Score range: {gdf['final_score'].min():.1f} - {gdf['final_score'].max():.1f}")
    return gdf