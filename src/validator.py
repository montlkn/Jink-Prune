import logging
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from sklearn.metrics import ndcg_score
import numpy as np
from typing import Dict  # Added import

logger = logging.getLogger(__name__)

def validate_scores(gdf: gpd.GeoDataFrame) -> Dict[str, float]:
    """Compute validation metrics for score distribution and diversity."""
    metrics = {}
    metrics['score_std'] = gdf['final_score'].std()
    metrics['score_mean'] = gdf['final_score'].mean()
    metrics['top_1_percentile'] = gdf['final_score'].quantile(0.99)
    
    # Spatial diversity (avg pairwise distance)
    coords = np.column_stack((gdf.geometry.centroid.x, gdf.geometry.centroid.y))
    from sklearn.metrics.pairwise import euclidean_distances
    distances = euclidean_distances(coords, coords)
    metrics['avg_pairwise_distance'] = distances[np.triu_indices(len(coords), k=1)].mean()
    
    # Icon recall (check for famous buildings)
    famous = ['empire state', 'chrysler', 'woolworth', 'flatiron']
    matches = gdf[gdf['des_addres'].str.lower().str.contains('|'.join(famous), na=False)]
    metrics['icon_recall'] = len(matches) / len(famous)
    
    return metrics

def plot_validations(gdf: gpd.GeoDataFrame, output_dir: str):
    """Generate validation plots."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    ax1.hist(gdf['final_score'], bins=50, alpha=0.7, color='skyblue')
    ax1.axvline(gdf['final_score'].quantile(0.99), color='red', linestyle='--', label='99th Percentile')
    ax1.set_title('Score Distribution')
    ax1.legend()
    
    ax2.scatter(gdf['build_year'], gdf['final_score'], alpha=0.6, s=20)
    ax2.set_title('Year vs Score')
    ax2.set_xlabel('Construction Year')
    ax2.set_ylabel('Final Score')
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/validation_plots.png", dpi=300)
    plt.close()

def main_validator(gdf: gpd.GeoDataFrame, config: Dict):
    """Validate and report on selected buildings."""
    metrics = validate_scores(gdf)
    logger.info("Validation Metrics:")
    for k, v in metrics.items():
        logger.info(f"  {k}: {v:.2f}")
    
    if metrics['score_std'] < 8:
        logger.warning("Low score standard deviation; may lack differentiation.")
    
    plot_validations(gdf, config['output']['file'].rsplit('/', 1)[0])
    
    # Print top 10 for manual inspection
    logger.info("\nTop 10 Buildings:")
    for i, row in gdf.head(10).iterrows():
        name = row.get('build_nme', row['des_addres'])
        logger.info(f"{i+1}. {name} (Score: {row['final_score']:.1f}, Year: {row['build_year']:.0f})")