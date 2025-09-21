import argparse
import logging
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '.')))
from config import load_config
from data_loader import main_loader
from feature_engineer import main_engineer
from scorer import main_scorer
from ml_model import main_ml_model
from selector import main_selector
from validator import main_validator
import geopandas as gpd

logger = logging.getLogger(__name__)

# In src/main.py
def main():
    parser = argparse.ArgumentParser(description="Jink Landmark Pruner")
    parser.add_argument('--config', default='configs/default.yaml', help='Path to config file')
    args = parser.parse_args()
    
    config = load_config(args.config)
    
    landmarks_path = os.path.abspath(config['data_paths']['landmarks'])
    pluto_path = os.path.abspath(config['data_paths'].get('pluto')) if config['data_paths'].get('pluto') else None
    streets_path = os.path.abspath(config['data_paths'].get('streets')) if config['data_paths'].get('streets') else None
    
    # Load and preprocess with sampling
    gdf = main_loader(
        config,
        config['data_paths']['landmarks'],
        config['data_paths'].get('pluto'),
        config['data_paths'].get('streets'),
        sample_n=1000  # Sample for testing
    )
    
    # Engineer features
    gdf = main_engineer(gdf, radii=[30, 300, 1000])
    
    # Score buildings
    gdf = main_scorer(gdf, config)
    gdf = main_ml_model(gdf, config)
    
    # Select top diverse buildings
    gdf = main_selector(gdf, config)
    
    # Validate and save
    main_validator(gdf, config)
    
    output_cols = [
        'des_addres', 'build_nme', 'build_type', 'style_prim', 'build_year',
        'arch_build', 'NumFloors', 'final_score', 'geometry'
    ]
    output_cols = [col for col in output_cols if col in gdf.columns]
    gdf[output_cols].to_csv(config['output']['file'], index=False)
    gdf[output_cols].to_file(config['output']['file'].replace('.csv', '.geojson'), driver='GeoJSON')
    
    logger.info(f"Saved {len(gdf)} buildings to {config['output']['file']}")

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    main()