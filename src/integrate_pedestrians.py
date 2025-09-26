import logging
import pandas as pd
import geopandas as gpd
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sodapy import Socrata
import requests  # Added to handle HTTPError

logger = logging.getLogger(__name__)

def integrate_pedestrians(gdf: gpd.GeoDataFrame, api_token: str = '4DErAvPKn7ZEoHcK4cUMXJUcN') -> gpd.GeoDataFrame:
    """Integrate pedestrian traffic data from NYC Open Data into landmark GeoDataFrame."""
    try:
        # Connect to NYC Open Data API with provided token
        client = Socrata('data.cityofnewyork.us', api_token)
        query = "SELECT x_sp, y_sp, ped_count, observation_date WHERE observation_date >= '2020-01-01' LIMIT 50000"
        logger.info("Fetching pedestrian data from NYC Open Data API...")
        ped_data = client.get("cqsj-cfgu", query=query)
        ped_df = pd.DataFrame.from_records(ped_data)
        
        # Validate and clean data
        if ped_df.empty:
            logger.warning("No pedestrian data returned from API; using zeros.")
            gdf['ped_traffic_mean'] = 0
        else:
            ped_df = ped_df.dropna(subset=['x_sp', 'y_sp', 'ped_count'])
            ped_df['x_sp'] = pd.to_numeric(ped_df['x_sp'], errors='coerce')
            ped_df['y_sp'] = pd.to_numeric(ped_df['y_sp'], errors='coerce')
            ped_df = ped_df[ped_df['x_sp'].notna() & ped_df['y_sp'].notna()]
            ped_gdf = gpd.GeoDataFrame(ped_df, geometry=gpd.points_from_xy(ped_df['x_sp'], ped_df['y_sp']), crs='EPSG:2263')
            
            # Aggregate: Mean ped_count per location
            recent_ped = ped_gdf.groupby(ped_gdf.geometry).agg({'ped_count': 'mean'}).reset_index()
            if recent_ped.empty:
                logger.warning("No valid pedestrian data after aggregation; using zeros.")
                gdf['ped_traffic_mean'] = 0
            else:
                # Spatial join: Nearest ped location to each landmark
                coords_land = np.column_stack((gdf.geometry.centroid.x, gdf.geometry.centroid.y))
                coords_ped = np.column_stack((recent_ped.geometry.x, recent_ped.geometry.y))
                nn = NearestNeighbors(n_neighbors=1).fit(coords_ped)
                distances, indices = nn.kneighbors(coords_land)
                gdf['ped_traffic_mean'] = recent_ped.iloc[indices.flatten()]['ped_count'].values
        
        # Normalize ped traffic (0-100 scale, handle zero max)
        max_traffic = gdf['ped_traffic_mean'].max()
        if max_traffic > 0:
            gdf['ped_traffic_norm'] = np.log1p(gdf['ped_traffic_mean']) / np.log1p(max_traffic) * 100
        else:
            gdf['ped_traffic_norm'] = 0  # Fallback if no traffic data
        logger.info(f"Integrated ped traffic: Mean {gdf['ped_traffic_norm'].mean():.1f}, Max {max_traffic:.0f}")
    
    except requests.exceptions.HTTPError as e:
        logger.error(f"API request failed: {str(e)}. Using default pedestrian traffic values.")
        gdf['ped_traffic_mean'] = 0
        gdf['ped_traffic_norm'] = 0
    except Exception as e:
        logger.error(f"Unexpected error in pedestrian integration: {str(e)}. Using default pedestrian traffic values.")
        gdf['ped_traffic_mean'] = 0
        gdf['ped_traffic_norm'] = 0
    
    return gdf