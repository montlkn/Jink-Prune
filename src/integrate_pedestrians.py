import logging
import pandas as pd
import geopandas as gpd
import numpy as np
import os
from sklearn.neighbors import NearestNeighbors
import shapely.wkt as wkt

logger = logging.getLogger(__name__)

def integrate_pedestrians(gdf: gpd.GeoDataFrame, config: dict, api_token: str = None) -> gpd.GeoDataFrame:
    """Integrate pedestrian traffic data from local CSV file."""
    
    pedestrian_file = config['data_paths']['pedestrians']
    
    if not os.path.exists(pedestrian_file):
        logger.warning(f"Pedestrian file not found at {pedestrian_file}. Using default values.")
        gdf['ped_traffic_mean'] = 0
        gdf['ped_traffic_norm'] = 0
        return gdf
    
    try:
        logger.info(f"Loading pedestrian data from {pedestrian_file}")
        ped_df = pd.read_csv(pedestrian_file, low_memory=False)
        
        logger.info(f"Loaded {len(ped_df)} pedestrian records")
        logger.info(f"Columns: {list(ped_df.columns[:20])}...")
        
        if 'the_geom' in ped_df.columns:
            ped_df = ped_df.dropna(subset=['the_geom'])
            logger.info(f"Parsing {len(ped_df)} geometries...")
            
            def safe_parse_geometry(geom_str):
                try:
                    return wkt.loads(geom_str) if isinstance(geom_str, str) else None
                except:
                    return None
            
            ped_df['geometry'] = ped_df['the_geom'].apply(safe_parse_geometry)
            ped_df = ped_df[ped_df['geometry'].notna()]
            logger.info(f"Successfully parsed {len(ped_df)} geometries")
        else:
            logger.warning("No 'the_geom' column found in pedestrian data")
            gdf['ped_traffic_mean'] = 0
            gdf['ped_traffic_norm'] = 0
            return gdf
        
        recent_years = config['pedestrian']['recent_years']
        temporal_periods = config['pedestrian']['temporal_periods']
        temporal_cols = [col for col in ped_df.columns 
                        if any(year in col for year in recent_years) 
                        and any(period in col for period in temporal_periods)]
        
        logger.info(f"Found {len(temporal_cols)} temporal columns")
        
        if not temporal_cols:
            logger.warning("No temporal count columns found")
            gdf['ped_traffic_mean'] = 0
            gdf['ped_traffic_norm'] = 0
            return gdf
        
        recent_cols = [col for col in temporal_cols 
                      if any(year in col for year in recent_years)]
        if not recent_cols:
            fallback = config['pedestrian']['fallback_columns']
            recent_cols = temporal_cols[-fallback:]
        
        logger.info(f"Using {len(recent_cols)} recent columns: {recent_cols[:5]}...")
        
        total_counts = []
        max_cols = config['pedestrian']['max_columns_to_use']
        for col in recent_cols[:max_cols]:
            if col in ped_df.columns:
                numeric_col = pd.to_numeric(ped_df[col], errors='coerce').fillna(0)
                total_counts.append(numeric_col)
        
        if total_counts:
            ped_df['total_ped_count'] = pd.concat(total_counts, axis=1).sum(axis=1)
        else:
            logger.warning("No valid numeric columns found")
            gdf['ped_traffic_mean'] = 0
            gdf['ped_traffic_norm'] = 0
            return gdf
        
        ped_df = ped_df[ped_df['total_ped_count'] > 0]
        logger.info(f"Found {len(ped_df)} locations with pedestrian counts > 0")
        
        if len(ped_df) == 0:
            logger.warning("No locations with positive pedestrian counts")
            gdf['ped_traffic_mean'] = 0
            gdf['ped_traffic_norm'] = 0
            return gdf
        
        ped_gdf = gpd.GeoDataFrame(ped_df, geometry='geometry', crs='EPSG:2263')
        
        logger.info("Performing spatial matching...")
        ped_centroids = ped_gdf.geometry.centroid
        coords_land = np.column_stack((gdf.geometry.centroid.x, gdf.geometry.centroid.y))
        coords_ped = np.column_stack((ped_centroids.x, ped_centroids.y))
        
        nn = NearestNeighbors(n_neighbors=1).fit(coords_ped)
        distances, indices = nn.kneighbors(coords_land)
        
        gdf['ped_traffic_mean'] = ped_gdf.iloc[indices.flatten()]['total_ped_count'].values
        
        normalization_scale = config['pedestrian']['normalization_scale']
        max_traffic = gdf['ped_traffic_mean'].max()
        if max_traffic > 0:
            gdf['ped_traffic_norm'] = np.log1p(gdf['ped_traffic_mean']) / np.log1p(max_traffic) * normalization_scale
        else:
            gdf['ped_traffic_norm'] = 0
        
        high_traffic_threshold = config['pedestrian']['high_traffic_threshold']
        logger.info(f"Pedestrian integration complete:")
        logger.info(f"  Mean traffic: {gdf['ped_traffic_norm'].mean():.1f}")
        logger.info(f"  Max traffic: {gdf['ped_traffic_norm'].max():.1f}")
        logger.info(f"  High traffic locations (>{high_traffic_threshold}): {(gdf['ped_traffic_norm'] > high_traffic_threshold).sum()}")
        
    except Exception as e:
        logger.error(f"Error in pedestrian integration: {str(e)}. Using default values.")
        gdf['ped_traffic_mean'] = 0
        gdf['ped_traffic_norm'] = 0
    
    return gdf