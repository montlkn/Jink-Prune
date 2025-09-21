import logging
import numpy as np
import geopandas as gpd
from sklearn.cluster import DBSCAN
from sklearn.metrics.pairwise import euclidean_distances
from typing import Dict

logger = logging.getLogger(__name__)

def mmr_select(candidates: gpd.GeoDataFrame, n_select: int, lambda_diversity: float = 0.6) -> gpd.GeoDataFrame:
    """Select diverse buildings using Maximal Marginal Relevance."""
    candidates = candidates.sort_values('final_score', ascending=False)
    centroids = candidates.geometry.centroid
    coords = np.column_stack((centroids.x, centroids.y))
    dist = euclidean_distances(coords, coords)
    sim = np.exp(-dist / (dist.mean() + 1e-6))  # Similarity [0,1]
    
    selected_idx = [0]  # Start with top-scored
    while len(selected_idx) < min(n_select, len(candidates)):
        remaining = [i for i in range(len(candidates)) if i not in selected_idx]
        mmr_scores = []
        for i in remaining:
            relev = candidates.iloc[i]['final_score']
            max_sim = max(sim[i, j] for j in selected_idx)
            mmr_scores.append(relev - lambda_diversity * max_sim)
        chosen = remaining[np.argmax(mmr_scores)]
        selected_idx.append(chosen)
    
    return candidates.iloc[selected_idx]

def cluster_and_select(gdf: gpd.GeoDataFrame, n_buildings: int, eps: float = 0.01) -> gpd.GeoDataFrame:
    """Cluster buildings with DBSCAN and select top diverse candidates."""
    centroids = gdf.geometry.centroid
    coords = np.column_stack((centroids.x, centroids.y))
    clustering = DBSCAN(eps=eps, min_samples=2).fit(coords)
    gdf['cluster'] = clustering.labels_
    
    candidates = gdf.sort_values('final_score', ascending=False).head(n_buildings * 2)
    selected = []
    for cluster_id in np.unique(candidates['cluster']):
        cluster_buildings = candidates[candidates['cluster'] == cluster_id]
        n_from_cluster = min(15, len(cluster_buildings))
        selected.extend(cluster_buildings.head(n_from_cluster).index.tolist())
    
    final_selection = selected[:n_buildings]
    return gdf.loc[final_selection].sort_values('final_score', ascending=False)

def main_selector(gdf: gpd.GeoDataFrame, config: Dict) -> gpd.GeoDataFrame:
    """Select top buildings with geographic diversity."""
    n_buildings = config['output']['n_buildings']
    gdf = cluster_and_select(gdf, n_buildings, eps=config.get('ml', {}).get('dbscan_eps', 0.01))
    gdf = mmr_select(gdf, n_buildings, lambda_diversity=0.6)
    logger.info(f"Selected {len(gdf)} buildings for output.")
    return gdf