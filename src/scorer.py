import logging
import pandas as pd
import geopandas as gpd
from sklearn.preprocessing import MinMaxScaler
from typing import Dict, List

logger = logging.getLogger(__name__)

def calculate_visual_impact(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Calculate visual impact based on era-adjusted height, style, and type."""
    gdf['era_height_score'] = 1.0
    for idx, row in gdf.iterrows():
        year, floors = row['build_year'], row.get('NumFloors', 5)
        if year < 1900:
            exceptional, notable = 10, 6
        elif year < 1920:
            exceptional, notable = 20, 12
        elif year < 1940:
            exceptional, notable = 60, 30
        elif year < 1980:
            exceptional, notable = 50, 25
        else:
            exceptional, notable = 60, 30
        if floors >= exceptional:
            gdf.at[idx, 'era_height_score'] = 7.0
        elif floors >= notable:
            gdf.at[idx, 'era_height_score'] = 4.0
        elif floors >= notable * 0.6:
            gdf.at[idx, 'era_height_score'] = 2.5

    style_impact = {
        'art deco': 2.5, 'international': 3.0, 'modernist': 3.0, 'beaux-arts': 2.8,
        'chicago school': 2.8, 'gothic revival': 2.3, 'neoclassical': 2.0
    }
    gdf['style_impact'] = 1.0
    for style, multiplier in style_impact.items():
        mask = gdf['style_prim'].str.contains(style, na=False)
        gdf.loc[mask, 'style_impact'] = multiplier

    type_prominence = {
        'skyscraper': 3.0, 'tower': 2.5, 'cathedral': 2.5, 'church': 2.0,
        'theater': 2.0, 'museum': 1.8, 'library': 1.5
    }
    gdf['type_prominence'] = 1.0
    for btype, bonus in type_prominence.items():
        mask = gdf['build_type'].str.contains(btype, na=False)
        gdf.loc[mask, 'type_prominence'] = bonus

    gdf['visual_impact'] = gdf['era_height_score'] * gdf['style_impact'] * gdf['type_prominence']
    return gdf

def calculate_accessibility(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Score accessibility based on corner location and street prominence."""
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

    gdf['accessibility'] = gdf['corner_score'] + gdf['street_score'] + gdf['access_score']
    return gdf

def calculate_storytelling(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Score narrative potential based on era and type."""
    story_periods = {(1850, 1880): 3, (1880, 1920): 4, (1920, 1940): 5, (1945, 1970): 3}
    gdf['story_score'] = 1
    for (start, end), bonus in story_periods.items():
        mask = (gdf['build_year'] >= start) & (gdf['build_year'] <= end)
        gdf.loc[mask, 'story_score'] += bonus

    story_types = {'theater': 3, 'church': 2, 'bank': 2, 'hotel': 2, 'skyscraper': 3}
    for btype, bonus in story_types.items():
        mask = gdf['build_type'].str.lower().str.contains(btype, na=False)
        gdf.loc[mask, 'story_score'] += bonus

    gdf['storytelling'] = gdf['story_score']
    return gdf

def normalize_and_combine(gdf: gpd.GeoDataFrame, weights: Dict[str, float]) -> gpd.GeoDataFrame:
    """Normalize scores and compute weighted sum."""
    components = ['visual_impact', 'contextual_surprise', 'architect_score', 'material_score', 'accessibility', 'storytelling']
    scaler = MinMaxScaler(feature_range=(0, 100))
    
    for comp in components:
        if comp in gdf.columns and gdf[comp].std() > 0:
            gdf[f'{comp}_norm'] = scaler.fit_transform(gdf[[comp]])
        else:
            gdf[f'{comp}_norm'] = 50  # Neutral for low-variance
            logger.warning(f"Low variance in {comp}; using neutral score.")

    gdf['rule_score'] = sum(gdf[f'{comp}_norm'] * weights.get(comp, 0) for comp in components)
    return gdf

def main_scorer(gdf: gpd.GeoDataFrame, config: Dict) -> gpd.GeoDataFrame:
    """Compute all rule-based scores and combine."""
    gdf = calculate_visual_impact(gdf)
    gdf = calculate_accessibility(gdf)
    gdf = calculate_storytelling(gdf)
    gdf = normalize_and_combine(gdf, config['weights'])
    logger.info("Rule-based scoring complete.")
    return gdf