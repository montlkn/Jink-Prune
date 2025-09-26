import argparse
import logging
import sys
import os
import pandas as pd
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '.')))
from config import load_config
from data_loader import main_loader
from feature_engineer import main_engineer
from scorer import main_scorer
from ml_model import main_ml_model, find_famous_empire_state, get_empire_state_mask
from selector import main_selector
from validator import main_validate
import geopandas as gpd
from integrate_pedestrians import integrate_pedestrians  # New import

logger = logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser(description="Jink Landmark Pruner")
    parser.add_argument('--config', default='configs/default.yaml', help='Path to config file')
    args = parser.parse_args()
    
    config = load_config(args.config)
    
    landmarks_path = os.path.abspath(config['data_paths']['landmarks'])
    pluto_path = os.path.abspath(config['data_paths'].get('pluto')) if config['data_paths'].get('pluto') else None
    streets_path = os.path.abspath(config['data_paths'].get('streets')) if config['data_paths'].get('streets') else None
    
    # Load and preprocess with full data
    gdf = main_loader(
        config,
        landmarks_path,
        pluto_path,
        streets_path,
    )
    
    # Integrate pedestrian traffic data
    gdf = integrate_pedestrians(gdf, api_token=None)  # Use None or your API token
    
    # Check for the real Empire State Building FIRST
    building, idx = find_famous_empire_state(gdf)
    if building is not None:
        print(f"\n=== FOUND REAL EMPIRE STATE BUILDING ===")
        print(f"Name: {building['build_nme']}")
        print(f"Address: {building['des_addres']}")
        print(f"Year: {building['build_year']}")
        print(f"Floors: {building.get('NumFloors', 'MISSING!')}")
        print(f"Architect: {building.get('arch_build', 'N/A')}")
        print(f"Style: {building.get('style_prim', 'N/A')}")
        print(f"Wikipedia: {building.get('popularity', 'N/A')}")
    else:
        print("Real Empire State Building not found!")
    
    # Engineer features
    gdf = main_engineer(gdf, radii=[30, 300, 1000])

    # DEBUG: Check contextual features are working
    print("\nDEBUG: Contextual Features")
    print(f"Height surprise range: {gdf['height_surprise_r300'].min():.2f} - {gdf['height_surprise_r300'].max():.2f}")
    print(f"Year surprise range: {gdf['year_surprise_r300'].min():.2f} - {gdf['year_surprise_r300'].max():.2f}")

    # Check CORRECT Empire State's contextual features
    empire_mask = get_empire_state_mask(gdf)
    if empire_mask.any():
        empire = gdf[empire_mask].iloc[0]
        print(f"CORRECT Empire State contextual features:")
        print(f"  Name: {empire['build_nme']}")
        print(f"  Height surprise: {empire['height_surprise_r300']}")
        print(f"  Year surprise: {empire['year_surprise_r300']}")
        print(f"  Material rarity: {empire.get('material_rarity', 'N/A')}")
        
        # Neighborhood analysis to understand why surprise = 0
        print(f"\nEmpire State Building Neighborhood Analysis:")
        print(f"Building year: {empire['build_year']}")
        print(f"Building floors: {empire['NumFloors']}")
        
        # Check era buildings (same as target calculation)
        era_mask = (gdf['build_year'] >= empire['build_year'] - 10) & (gdf['build_year'] <= empire['build_year'] + 10)
        era_buildings = gdf[era_mask]
        print(f"Buildings in era (1921-1941): {len(era_buildings)}")
        if len(era_buildings) > 0:
            print(f"Era average floors: {era_buildings['NumFloors'].mean():.1f}")
            print(f"Era floor range: {era_buildings['NumFloors'].min():.0f} - {era_buildings['NumFloors'].max():.0f}")
    
    # Score with rules first
    gdf = main_scorer(gdf, config)

    # Score buildings with ML model
    gdf = main_ml_model(gdf, config)

    # DEBUG: Check Empire State ranking after ML
    empire_mask = get_empire_state_mask(gdf)
    if empire_mask.any():
        empire = gdf[empire_mask].iloc[0]
        empire_rank = (gdf['final_score'] > empire['final_score']).sum() + 1
        print(f"\nEmpire State FINAL RESULT: Score {empire['final_score']:.1f}, Rank {empire_rank}")
        print(f"  Name: {empire['build_nme']}")
        print(f"  Address: {empire['des_addres']}")
        print(f"  Height: {empire.get('NumFloors', 'N/A')} floors")
        print(f"  Wikipedia: {empire.get('popularity', 'N/A')}")
        print(f"  Height anomaly: {empire.get('height_surprise_r300', 'N/A')}")
        print(f"  Year anomaly: {empire.get('year_surprise_r300', 'N/A')}")
    else:
        print("Famous Empire State Building not found in dataset")

    # Show top 10 for comparison
    print("\nTop 10 buildings after ML:")
    top_10 = gdf.nlargest(10, 'final_score')
    for i, (_, building) in enumerate(top_10.iterrows(), 1):
        if pd.isna(building['build_nme']) or building['build_nme'] == '0' or building['build_nme'].strip() == '':
            logger.warning(f"Top 10 building at rank {i} has invalid name: {building['build_nme']}")
        print(f"{i}. {building['build_nme']} - {building['final_score']:.1f}")

    # Select and validate
    selected_gdf = main_selector(gdf, config)
    selected_gdf = selected_gdf.drop_duplicates(subset=['BBL', 'des_addres', 'geometry'])
    main_validate(gdf, selected_gdf, config)
    
    output_cols = [
        'des_addres', 'Borough', 'build_nme', 'build_type', 'style_prim', 'build_year',
        'arch_build', 'NumFloors', 'final_score', 'geometry'
    ]
    output_cols = [col for col in output_cols if col in selected_gdf.columns]
    
    selected_gdf[output_cols].to_csv(config['output']['file'], index=False)
    selected_gdf[output_cols].to_file(config['output']['file'].replace('.csv', '.geojson'), driver='GeoJSON')
    
    logger.info(f"Saved {len(selected_gdf)} buildings to {config['output']['file']}")

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    main()