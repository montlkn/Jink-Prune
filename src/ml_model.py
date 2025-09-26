import logging
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from typing import Dict
import geopandas as gpd

logger = logging.getLogger(__name__)

def find_famous_empire_state(gdf):
    """Find the actual famous Empire State Building (not the bank)."""
    
    # Strategy 1: Exact name match
    exact_match = gdf[gdf['build_nme'] == 'Empire State Building']
    if len(exact_match) > 0:
        return exact_match.iloc[0], exact_match.index[0]
    
    # Strategy 2: Address-based (350 Fifth Avenue)
    address_match = gdf[gdf['des_addres'].str.contains('350.*[Ff]ifth', case=False, na=False)]
    if len(address_match) > 0:
        return address_match.iloc[0], address_match.index[0]
    
    # Strategy 3: Year + architect combination (Shreve, Lamb & Harmon, 1931)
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
        'height_surprise_r300', 'year_surprise_r300', 'contextual_surprise',
        'is_individual_landmark', 'is_historic_district', 'build_year',
        'NumFloors_z_decade', 'build_year_z_style_family'
    ]
    features = gdf[[col for col in feature_cols if col in gdf.columns]].fillna(0)
    
    # Scale features
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)
    return pd.DataFrame(features_scaled, columns=features.columns, index=gdf.index)

def create_contextual_target(gdf: gpd.GeoDataFrame) -> np.ndarray:
    """Create target for ML training with softer iconic boost."""
    target = np.zeros(len(gdf))
    gdf_reset = gdf.reset_index(drop=True)
    
    # Height context
    for pos, (_, building) in enumerate(gdf_reset.iterrows()):
        era_mask = (gdf_reset['build_year'] >= building['build_year'] - 10) & (gdf_reset['build_year'] <= building['build_year'] + 10)
        era_buildings = gdf_reset[era_mask]
        if len(era_buildings) > 1:
            era_avg_height = era_buildings['NumFloors'].mean()
            height_ratio = building['NumFloors'] / max(era_avg_height, 1)
            target[pos] += min(height_ratio * 15, 60)
    
    # Cultural recognition (Wikipedia)
    target += gdf_reset['popularity'] * 40
    
    # Material and architect
    if 'material_rarity' in gdf_reset.columns:
        target += np.clip(gdf_reset['material_rarity'] * 20, 0, 20)
    if 'architect_score' in gdf_reset.columns:
        target += np.clip(gdf_reset['architect_score'], 0, 10)
    target += np.clip(np.log1p(gdf_reset['NumFloors']) * 2, 0, 10)
    
    # Soft iconic boost
    iconic_list = [
        'Empire State Building', 'Chrysler Building', 'Woolworth Building', 'Flatiron Building',
        'Guggenheim Museum', 'Rockefeller Center', 'Statue of Liberty', 'Brooklyn Bridge',
        'Grand Central Terminal', 'One World Trade Center', "St. Patrick's Cathedral",
        'Seagram Building', 'Museum of Modern Art', 'Whitney Museum', 'Hearst Tower',
        'TWA Terminal', 'New York City Hall', 'Trinity Church', 'New York Public Library',
        'Summit One Vanderbilt', 'General Electric Building'
    ]
    iconic_mask = (
        gdf_reset['build_nme'].str.contains('|'.join(iconic_list), case=False, na=False) |
        gdf_reset['des_addres'].str.contains('|'.join(iconic_list), case=False, na=False)
    )
    target[iconic_mask] += 20  # Reduced from 60 to 20 for less hard-coding
    
    # Debug Empire State
    empire_matches = gdf_reset[gdf_reset['build_nme'] == 'Empire State Building']
    if len(empire_matches) > 0:
        empire_pos = empire_matches.index[0]
        print(f"Empire State target score: {target[empire_pos]:.1f}")
        
        empire_row = gdf_reset.iloc[empire_pos]
        era_mask = (gdf_reset['build_year'] >= empire_row['build_year'] - 10) & (gdf_reset['build_year'] <= empire_row['build_year'] + 10)
        era_buildings = gdf_reset[era_mask]
        era_avg_height = era_buildings['NumFloors'].mean()
        height_ratio = empire_row['NumFloors'] / max(era_avg_height, 1)
        
        print(f"Empire State era buildings: {len(era_buildings)}")
        print(f"Era average height: {era_avg_height:.1f} floors")
        print(f"Height ratio: {height_ratio:.1f}x")
    
    return target

def main_ml_model(gdf: gpd.GeoDataFrame, config: Dict) -> gpd.GeoDataFrame:
    """Train XGBoost model and combine with rule-based scores."""
    
    # Prepare features and target
    features = create_ml_features(gdf)
    target = create_contextual_target(gdf)
    
    # Train XGBoost model
    model_params = {
        'n_estimators': config.get('ml', {}).get('n_estimators', 100),
        'learning_rate': 0.1,
        'max_depth': 5,
        'random_state': 42
    }
    model = XGBRegressor(**model_params)
    model.fit(features, target)
    
    # Predict ML scores
    ml_scores = model.predict(features)
    
    # Scale to 0-100 range with fixed cap
    if ml_scores.max() > 0:
        gdf['ml_score'] = np.clip((ml_scores / 200) * 100, 0, 100)
    else:
        gdf['ml_score'] = 50
    
    # Blend with rule_score if available
    if 'rule_score' in gdf.columns:
        gdf['final_score'] = 0.75 * gdf['ml_score'] + 0.25 * gdf['rule_score']  # More weight to ML
    else:
        gdf['final_score'] = gdf['ml_score']
    
    # DEBUG: Check Empire State
    empire_matches = gdf[gdf['build_nme'] == 'Empire State Building']
    if len(empire_matches) > 0:
        empire = empire_matches.iloc[0]
        empire_rank = (gdf['final_score'] > empire['final_score']).sum() + 1
        empire_pos = empire_matches.index[0]
        empire_target_pos = gdf.index.get_loc(empire_pos)
        print(f"Empire State: Target Score {target[empire_target_pos]:.1f}, ML Score {empire['ml_score']:.1f}, Final Score {empire['final_score']:.1f}, Rank {empire_rank}")
    else:
        print("Empire State Building not found!")
    
    logger.info(f"ML scoring complete. Score range: {gdf['final_score'].min():.1f} - {gdf['final_score'].max():.1f}")
    return gdf