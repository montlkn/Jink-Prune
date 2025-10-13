import logging
import pandas as pd
import geopandas as gpd
import re
import os
from typing import Optional
from pyproj import CRS
import shapely.wkt as wkt

logger = logging.getLogger(__name__)

CRS_WGS84 = CRS('EPSG:4326')
CRS_PROJECTED = CRS('EPSG:2263')  # NY State Plane


def load_landmarks(landmarks_path: str, sample_n: Optional[int] = None) -> gpd.GeoDataFrame:
    """Load and clean landmarks CSV, optionally sampling rows."""
    logger.info(f"Attempting to load landmarks from: {landmarks_path}")
    if not os.path.exists(landmarks_path):
        raise FileNotFoundError(f"Landmarks file not found: {landmarks_path}")
    
    df = pd.read_csv(landmarks_path, low_memory=False)
    logger.info(f"Loaded {len(df)} raw landmark rows.")
    
    # Sample if requested
    if sample_n is not None:
        if sample_n > len(df):
            logger.warning(f"Requested {sample_n} rows, but only {len(df)} available; using all.")
        else:
            df = df.sample(n=sample_n, random_state=42)
            logger.info(f"Sampled {len(df)} rows.")
    
    # Parse geometry (assume 'the_geom' is WKT)
    df['geometry'] = df['the_geom'].apply(lambda x: wkt.loads(x) if isinstance(x, str) else None)
    gdf = gpd.GeoDataFrame(df, geometry='geometry', crs=CRS_WGS84).to_crs(CRS_PROJECTED)
    
    # Clean columns
    gdf = gdf.rename(columns={
        'Des_Addres': 'des_addres', 'Date_Combo': 'build_year',
        'Style_Prim': 'style_prim', 'Arch_Build': 'arch_build',
        'Mat_Prim': 'mat_prim', 'Build_Type': 'build_type', 'Build_Nme': 'build_nme'
    })
    
    # Extract numeric year (handles things like "c. 1912" or "1890-1900")
    gdf['build_year'] = pd.to_numeric(
        gdf['build_year'].astype(str).apply(lambda x: re.search(r'\d{4}', x).group(0) if re.search(r'\d{4}', x) else None),
        errors='coerce'
    )
    year_median = gdf['build_year'].median()
    gdf['build_year'] = gdf['build_year'].fillna(year_median)
    
    # Landmark flags
    gdf['is_historic_district'] = gdf['Hist_Dist'].notna().astype(int)
    gdf['is_individual_landmark'] = ((gdf['LM_Orig'] == 1) | (gdf['LM_New'] == 1)).astype(int)
    
    # De-dup by BBL or normalized address
    gdf = gdf.drop_duplicates(subset=['BBL'] if 'BBL' in gdf.columns else ['des_addres'])
    logger.info(f"After de-dup: {len(gdf)} rows.")
    
    # Validate geometry
    invalid_geom = gdf[~gdf.geometry.is_valid].shape[0]
    if invalid_geom > 0:
        logger.warning(f"Invalid geometries detected; cleaning {invalid_geom} rows.")
        gdf = gdf[gdf.geometry.is_valid]
    
    return gdf


def integrate_pluto(gdf: gpd.GeoDataFrame, pluto_path: str) -> gpd.GeoDataFrame:
    """Integrate PLUTO data for building heights and areas."""
    if not pluto_path or not os.path.exists(pluto_path):
        logger.warning(f"PLUTO path {pluto_path} not found; skipping.")
        return gdf
    
    pluto = gpd.read_file(pluto_path)
    pluto = pluto.to_crs(gdf.crs)
    
    gdf = gpd.sjoin(gdf, pluto[['BBL', 'NumFloors', 'BldgArea', 'geometry']], how='left', predicate='intersects')
    gdf['NumFloors'] = gdf['NumFloors'].fillna(1)
    gdf['BldgArea'] = gdf['BldgArea'].fillna(gdf['BldgArea'].median())
    logger.info("PLUTO integration complete.")
    return gdf


def integrate_streets(gdf: gpd.GeoDataFrame, streets_path: str) -> gpd.GeoDataFrame:
    """Add corner building flag using vectorized operations."""
    if not streets_path or not os.path.exists(streets_path):
        logger.warning(f"Streets path {streets_path} not found; skipping.")
        gdf['corner_building'] = 0
        return gdf
    
    streets = gpd.read_file(streets_path).to_crs(gdf.crs)
    
    # Vectorized approach: buffer buildings and count intersecting streets
    buffered = gdf.geometry.buffer(30)  # 30-foot buffer
    buffered_gdf = gpd.GeoDataFrame(geometry=buffered, index=gdf.index)
    
    intersections = gpd.sjoin(buffered_gdf, streets, predicate='intersects')
    street_counts = intersections.groupby(intersections.index)['full_stree'].nunique()
    
    gdf['corner_building'] = (street_counts >= 2).astype(int).reindex(gdf.index, fill_value=0)
    logger.info("Streets integration complete.")
    return gdf


def apply_early_filter(gdf, config):
    filters = config.get("filters", {
        "min_year": 1600,
        "max_year": 2025,
        "include_unknown_years": True,
        "interesting_types": []  # fallback
    })

    if "build_year" in gdf.columns:
        gdf = gdf[gdf["build_year"].fillna(1900).between(filters["min_year"], filters["max_year"])]

    # optional type filter (silently skipped if column missing)
    if filters.get("interesting_types") and "build_type" in gdf.columns:
        pattern = "|".join(filters["interesting_types"])
        gdf = gdf[gdf["build_type"].astype(str).str.contains(pattern, case=False, na=False)]

    return gdf


def main_loader(config: dict, landmarks_path: str, pluto_path: Optional[str], streets_path: Optional[str], sample_n: Optional[int] = None) -> gpd.GeoDataFrame:
    """Main data loading pipeline."""
    gdf = load_landmarks(landmarks_path, sample_n)
    gdf = integrate_pluto(gdf, pluto_path)
    gdf = integrate_streets(gdf, streets_path)
    gdf = apply_early_filter(gdf, config)
    logger.info(f"Final loaded dataset: {len(gdf)} rows.")
    return gdf
