import logging
import numpy as np
import geopandas as gpd
from sklearn.cluster import DBSCAN
from typing import Dict
import re
import pandas as pd

logger = logging.getLogger(__name__)

def main_selector(gdf: gpd.GeoDataFrame, config: Dict) -> gpd.GeoDataFrame:
    """Selector with complex expansion - select diverse representatives but include all complex members."""
    
    original_count = len(gdf)
    if 'is_complex_representative' in gdf.columns:
        representatives = gdf[gdf['is_complex_representative']].copy()
        logger.info(f"Selecting from {len(representatives)} representatives (filtered from {original_count} total)")
    else:
        representatives = gdf.copy()
        logger.info(f"No complex data found, using all {len(representatives)} buildings")
    
    iconic_list = config.get('iconic_buildings', {}).get('list', [])
    selection_boost = config.get('iconic_buildings', {}).get('selection_boost', 10)
    
    iconic_mask = (
        representatives['build_nme'].str.contains('|'.join(iconic_list), case=False, na=False) |
        representatives['des_addres'].str.contains('|'.join(iconic_list), case=False, na=False)
    )
    representatives['final_score'] = representatives['final_score'] + iconic_mask * selection_boost
    logger.info(f"Applied soft score boost to {iconic_mask.sum()} iconic representatives")
    
    sorted_representatives = representatives.sort_values('final_score', ascending=False)
    logger.info(f"Working with {len(sorted_representatives)} representative candidates")
    
    n_select = config.get('output', {}).get('n_buildings', 3800)
    selected_representatives = sorted_representatives.head(n_select)
    
    logger.info(f"Selected top {len(selected_representatives)} representatives by score")
    
    final_output = []
    diversity_count = 0
    
    logger.info(f"Expanding {len(selected_representatives)} representatives to include complex members...")
    
    for _, rep in selected_representatives.iterrows():
        if 'complex_size' in gdf.columns and gdf.loc[rep.name, 'complex_size'] > 1:
            rep_name = rep['build_nme']
            if ':' in rep_name:
                complex_prefix = rep_name.split(':')[0].strip()
                complex_mask = gdf['build_nme'].str.contains(f'^{re.escape(complex_prefix)}:', na=False, regex=True)
                complex_buildings = gdf[complex_mask]
                final_output.append(complex_buildings)
                logger.info(f"Added {len(complex_buildings)} buildings from '{complex_prefix}' complex (counts as 1 for diversity)")
            else:
                final_output.append(gdf[gdf.index == rep.name])
        else:
            final_output.append(gdf[gdf.index == rep.name])
        
        diversity_count += 1
    
    result = pd.concat(final_output, ignore_index=True)
    result = result.drop_duplicates(subset=['des_addres', 'build_nme'])
    
    logger.info(f"Selected {diversity_count} diverse architectural choices, output {len(result)} total buildings")
    logger.info(f"Diversity maintained while including complete building complexes")
    
    return result