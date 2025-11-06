import logging
import pandas as pd
import geopandas as gpd
import re
import os
from typing import Optional, List
from pyproj import CRS
import shapely.wkt as wkt
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed

logger = logging.getLogger(__name__)

def get_crs(config: dict, crs_type: str):
    """Get CRS from config."""
    return CRS(config['crs'][crs_type])

def fetch_existing_wikipedia_pages_batch(page_titles: List[str], session: requests.Session, config: dict) -> set:
    existing_pages = set()
    base_url = "https://en.wikipedia.org/w/api.php"
    params = {"action": "query", "format": "json", "titles": "|".join(page_titles), "prop": "info", "redirects": 1}
    timeout = config['wikipedia']['timeout']
    try:
        response = session.get(base_url, params=params, timeout=timeout)
        response.raise_for_status()
        data = response.json()
        pages = data.get("query", {}).get("pages", {})
        for page_id, page_info in pages.items():
            if "missing" not in page_info and 'title' in page_info:
                existing_pages.add(page_info['title'])
    except requests.RequestException as e:
        logger.error(f"Wikipedia API request failed: {e}")
    return existing_pages

def load_landmarks(landmarks_path: str, config: dict, sample_n: Optional[int] = None) -> gpd.GeoDataFrame:
    logger.info(f"Attempting to load landmarks from: {landmarks_path}")
    df = pd.read_csv(landmarks_path, low_memory=False)
    logger.info(f"Loaded {len(df)} raw landmark rows.")
    if sample_n:
        df = df.sample(n=min(sample_n, len(df)), random_state=42)
        logger.info(f"Sampled {len(df)} rows.")
    
    # Determine geometry column (supports multiple schema variants)
    geometry_column = None
    geometry_source_crs = 'wgs84'
    geometry_candidates = [
        ('the_geom', 'wgs84'),
        ('geometry_footprint', 'wgs84'),
        ('geometry', 'projected'),
        ('geom', 'wgs84'),
        ('wkt_geometry', 'wgs84')
    ]
    for candidate, crs_key in geometry_candidates:
        if candidate in df.columns:
            geometry_column = candidate
            geometry_source_crs = crs_key
            break
    if geometry_column is None:
        raise KeyError("Landmark input must include a geometry column (e.g., 'the_geom' or 'geometry').")

    def parse_geometry(value):
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return None
        if hasattr(value, 'geom_type'):
            return value  # already a shapely geometry
        if isinstance(value, str):
            value = value.strip()
            if not value:
                return None
            try:
                return wkt.loads(value)
            except Exception:
                logger.warning("Failed to parse geometry WKT; setting geometry to None.")
                return None
        return None

    df['geometry'] = df[geometry_column].apply(parse_geometry)

    # Harmonize column names across different source schemas
    def ensure_column(target: str, candidates):
        if target in df.columns:
            return
        for col in candidates:
            if col in df.columns:
                df[target] = df[col]
                return

    ensure_column('des_addres', ['Des_Addres', 'des_addres', 'address', 'Address', 'address_normalized'])
    ensure_column('build_year', ['Date_Combo', 'build_year', 'year_built', 'construction_year'])
    ensure_column('style_prim', ['Style_Prim', 'style_prim', 'style'])
    ensure_column('arch_build', ['Arch_Build', 'arch_build', 'architect'])
    ensure_column('mat_prim', ['Mat_Prim', 'mat_prim', 'mat_primary'])
    ensure_column('build_type', ['Build_Type', 'build_type', 'building_type'])
    ensure_column('build_nme', ['Build_Nme', 'build_nme', 'building_name'])
    ensure_column('Hist_Dist', ['Hist_Dist', 'historic_district'])
    
    CRS_WGS_84 = get_crs(config, 'wgs84')
    CRS_PROJECTED = get_crs(config, 'projected')
    
    source_crs = get_crs(config, geometry_source_crs)
    gdf = gpd.GeoDataFrame(df, geometry='geometry', crs=source_crs).to_crs(CRS_PROJECTED)
    
    # Ensure required fields exist even if missing in source
    required_defaults = {
        'des_addres': 'Unknown address',
        'build_year': None,
        'style_prim': 'unknown',
        'arch_build': 'unknown',
        'mat_prim': 'unknown',
        'build_type': 'unknown',
        'build_nme': 'Unknown Building',
        'Hist_Dist': None,
    }
    for column, default in required_defaults.items():
        if column not in gdf.columns:
            gdf[column] = default
        else:
            if column == 'build_year':
                continue  # handled separately below
            if default is not None:
                gdf[column] = gdf[column].fillna(default)

    build_year_numeric = pd.to_numeric(gdf['build_year'].astype(str).str.extract(r'(\d{4})')[0], errors='coerce')
    gdf['build_year'] = build_year_numeric.fillna(build_year_numeric.median())
    gdf['is_historic_district'] = gdf['Hist_Dist'].notna().astype(int)

    logger.info("Starting optimized Wikipedia page existence check...")
    session = requests.Session()
    user_agent = config['wikipedia']['user_agent']
    session.headers.update({'User-Agent': user_agent})

    def get_wiki_name(row):
        name = str(row.get('build_nme', '')).strip()
        
        aliases = config.get('wikipedia_aliases', {})
        if name in aliases:
            return aliases[name]
        
        if name and not name.isdigit(): return name
        address = str(row.get('des_addres', '')).strip()
        if address: return address.title()
        return ""
    
    gdf['wiki_name'] = gdf.apply(get_wiki_name, axis=1)
    unique_names = [name for name in gdf['wiki_name'].unique() if name]
    all_existing_pages = set()
    batch_size = config['wikipedia']['batch_size']
    name_batches = [unique_names[i:i + batch_size] for i in range(0, len(unique_names), batch_size)]

    max_workers = config['wikipedia']['max_workers']
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(fetch_existing_wikipedia_pages_batch, batch, session, config) for batch in name_batches]
        for future in as_completed(futures):
            all_existing_pages.update(future.result())

    logger.info(f"Finished checking. Found {len(all_existing_pages)} existing Wikipedia pages.")
    gdf['popularity'] = gdf['wiki_name'].apply(lambda name: 1.0 if name in all_existing_pages else 0.0)
    
    if not all_existing_pages:
        gdf['significance_label'] = gdf['is_historic_district'] * 0.5
    else:
        gdf['significance_label'] = gdf['popularity'] + gdf['is_historic_district'] * 0.5
    
    logger.info(f"Added significance_label: mean={gdf['significance_label'].mean():.2f}, std={gdf['significance_label'].std():.2f}")
    gdf = gdf.drop_duplicates(subset=['BBL', 'des_addres', 'geometry'])
    logger.info(f"After de-dup: {len(gdf)} rows.")
    
    invalid_geom_mask = ~gdf.geometry.is_valid
    if invalid_geom_mask.any():
        logger.warning(f"Removed {invalid_geom_mask.sum()} invalid geometries.")
        gdf = gdf[~invalid_geom_mask]
        
    return gdf

def integrate_pluto(gdf: gpd.GeoDataFrame, pluto_path: str) -> gpd.GeoDataFrame:
    """Integrates PLUTO data, using a cache for speed."""
    cache_path = os.path.join(os.path.dirname(pluto_path), 'pluto_cache.geoparquet')
    if os.path.exists(cache_path):
        logger.info(f"Loading PLUTO data from cache: {cache_path}")
        pluto_gdf = gpd.read_parquet(cache_path)
    else:
        logger.info(f"PLUTO cache not found. Loading from shapefile (this will be slow the first time)...")
        if not pluto_path or not os.path.exists(pluto_path):
            logger.warning("PLUTO path not found. Setting default NumFloors=5.")
            gdf['NumFloors'] = 5
            return gdf
        pluto_gdf = gpd.read_file(pluto_path)
        logger.info(f"Saving PLUTO data to cache for future runs: {cache_path}")
        pluto_gdf.to_parquet(cache_path)
    
    pluto_subset = pluto_gdf[['BBL', 'NumFloors']].copy()
    gdf = gdf.merge(pluto_subset, on='BBL', how='left')
    gdf['NumFloors'] = gdf['NumFloors'].fillna(5)

    logger.info("PLUTO integration complete.")
    return gdf

def integrate_streets(gdf: gpd.GeoDataFrame, streets_path: str) -> gpd.GeoDataFrame:
    """Integrates streets data for corner detection, using a cache for speed."""
    cache_path = os.path.join(os.path.dirname(streets_path), 'streets_cache.geoparquet')
    if os.path.exists(cache_path):
        logger.info(f"Loading streets data from cache: {cache_path}")
        streets = gpd.read_parquet(cache_path)
    else:
        logger.info(f"Streets cache not found. Loading from shapefile...")
        if not streets_path or not os.path.exists(streets_path):
            gdf['corner_building'] = 0
            return gdf
        streets = gpd.read_file(streets_path).to_crs(gdf.crs)
        logger.info(f"Saving streets data to cache: {cache_path}")
        streets.to_parquet(cache_path)
    
    buildings_on_streets = gpd.sjoin(gdf, streets, how='inner', predicate='intersects')
    street_counts = buildings_on_streets.groupby(buildings_on_streets.index)['full_stree'].nunique()
    gdf['corner_building'] = (street_counts.reindex(gdf.index, fill_value=0) > 1).astype(int)
    logger.info("Streets integration complete.")
    return gdf

def apply_early_filter(gdf: gpd.GeoDataFrame, config: dict) -> gpd.GeoDataFrame:
    logger.info(f"Before quality filter: {len(gdf)} buildings")
    
    missing_address = ~(
        gdf['des_addres'].notna() &
        (gdf['des_addres'] != '0') &
        (gdf['des_addres'].str.strip() != '')
    )
    missing_year = ~(
        gdf['build_year'].notna() &
        (gdf['build_year'] > 0)
    )
    missing_architect = ~(
        gdf['arch_build'].notna() &
        (gdf['arch_build'].str.strip() != '') &
        (gdf['arch_build'].str.lower() != 'not determined')
    )
    missing_style = ~(
        gdf['style_prim'].notna() &
        (gdf['style_prim'].str.strip() != '') &
        (gdf['style_prim'].str.lower() != 'not determined')
    )
    
    gdf['missing_address'] = missing_address
    gdf['missing_year'] = missing_year
    gdf['missing_architect'] = missing_architect
    gdf['missing_style'] = missing_style
    
    required_missing = missing_address | missing_year | missing_architect | missing_style
    gdf['is_quality_complete'] = ~required_missing
    
    def compose_missing_fields(row):
        missing = []
        if row['missing_address']:
            missing.append('address')
        if row['missing_architect']:
            missing.append('architect')
        if row['missing_style']:
            missing.append('style')
        if row['missing_year']:
            missing.append('year')
        return ', '.join(missing)
    
    gdf['missing_fields'] = gdf.apply(compose_missing_fields, axis=1)
    
    complete_count = gdf['is_quality_complete'].sum()
    logger.info(f"{complete_count} buildings have complete core fields; {len(gdf) - complete_count} have gaps but were retained.")
    
    placeholder_mask = (
        gdf['build_nme'].str.match(r'building\\s+\\d+', case=False, na=False) |
        gdf['des_addres'].str.contains('no_address', case=False, na=False)
    )
    removed_placeholders = placeholder_mask.sum()
    if removed_placeholders > 0:
        gdf = gdf[~placeholder_mask].copy()
        logger.info(f"Removed {removed_placeholders} placeholder buildings lacking usable identifiers.")
    
    gdf = gdf[gdf['build_year'] <= config['filters']['max_year']]
    
    icon_types = config['filters']['icon_types']
    icon_styles = config['filters']['icon_styles']
    
    selection_mask = (
        (gdf['NumFloors'] >= config['filters']['min_floors']) |
        gdf['build_type'].str.contains('|'.join(icon_types), case=False, na=False) |
        gdf['style_prim'].str.contains('|'.join(icon_styles), case=False, na=False) |
        (gdf['popularity'] > 0) |
        (gdf['build_year'] < 1950)
    )
    gdf['passes_iconic_filter'] = selection_mask
    logger.info(f"{selection_mask.sum()} buildings pass the iconic/style filter; {(~selection_mask).sum()} fall outside but remain for scoring.")
    return gdf

def main_loader(config: dict, landmarks_path: str, pluto_path: Optional[str], streets_path: Optional[str], sample_n: Optional[int] = None) -> gpd.GeoDataFrame:
    """Main data loading and integration pipeline."""
    gdf = load_landmarks(landmarks_path, config, sample_n)
    gdf = integrate_pluto(gdf, pluto_path)
    gdf = integrate_streets(gdf, streets_path)
    gdf = apply_early_filter(gdf, config)
    logger.info(f"Final loaded dataset: {len(gdf)} rows.")
    return gdf
