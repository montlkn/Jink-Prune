import logging
import numpy as np
import geopandas as gpd
from sklearn.cluster import DBSCAN
from typing import Dict

logger = logging.getLogger(__name__)

def main_selector(gdf: gpd.GeoDataFrame, config: Dict) -> gpd.GeoDataFrame:
    """Selector with soft boost for iconic buildings."""
    
    # Soft boost for iconic buildings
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
    gdf['final_score'] = gdf['final_score'] + iconic_mask * 10  # Soft boost of +10
    logger.info(f"Applied soft score boost to {iconic_mask.sum()} iconic buildings")
    
    # Sort by score descending
    sorted_candidates = gdf.sort_values('final_score', ascending=False)
    logger.info(f"Working with {len(sorted_candidates)} candidates")
    
    # Use larger clusters (1000m) for geographic spread
    centroids = sorted_candidates.geometry.centroid
    coords = np.column_stack((centroids.x, centroids.y))
    
    # Fast clustering with reasonable distance
    clustering = DBSCAN(eps=1000, min_samples=1, metric='euclidean').fit(coords)
    sorted_candidates['geo_cluster'] = clustering.labels_
    
    # Select buildings with geographic diversity
    n_select = config.get('output', {}).get('n_buildings', 3800)
    selected = []
    used_clusters = set()
    
    # First pass: one building per geographic cluster
    for idx, row in sorted_candidates.iterrows():
        if len(selected) >= n_select:
            break
        cluster = row['geo_cluster']
        if cluster not in used_clusters:
            selected.append(idx)
            used_clusters.add(cluster)
    
    # Second pass: fill remaining slots
    if len(selected) < n_select:
        remaining = sorted_candidates.index.difference(selected)
        additional = remaining[:n_select - len(selected)]
        selected.extend(additional)
    
    result = sorted_candidates.loc[selected[:n_select]]
    
    # Basic deduplication
    result = result.drop_duplicates(subset=['des_addres', 'build_nme'])
    
    logger.info(f"Selected {len(result)} buildings with geographic spread")
    return result