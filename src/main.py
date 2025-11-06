import argparse
import logging
import sys
import os
import pandas as pd
from tqdm import tqdm
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '.')))
from config import load_config
from data_loader import main_loader
from feature_engineer import main_engineer
from scorer import main_scorer
from ml_model import main_ml_model, find_famous_empire_state, get_empire_state_mask

from validator import main_validate
import geopandas as gpd
from integrate_pedestrians import integrate_pedestrians

logger = logging.getLogger(__name__)

def debug_jefferson_market(gdf, step_name):
    """Debug function to track Jefferson Market Library/Courthouse through pipeline."""
    jefferson_check = gdf[gdf['build_nme'].str.contains('Jefferson', case=False, na=False)]
    if len(jefferson_check) > 0:
        jefferson = jefferson_check.iloc[0]
        print(f"\n=== JEFFERSON MARKET DEBUG - {step_name.upper()} ===")
        print(f"  Building name: {jefferson['build_nme']}")
        print(f"  Address: {jefferson['des_addres']}")
        print(f"  Year: {jefferson.get('build_year', 'N/A')}")
        print(f"  Style: {jefferson.get('style_prim', 'N/A')}")
        print(f"  Floors: {jefferson.get('NumFloors', 'N/A')}")
        print(f"  Popularity: {jefferson.get('popularity', 'N/A')}")
        print(f"  Significance label: {jefferson.get('significance_label', 'N/A')}")
        print(f"  Material rarity: {jefferson.get('material_rarity', 'N/A')}")
        print(f"  Architect score: {jefferson.get('architect_score', 'N/A')}")
        print(f"  Contextual surprise: {jefferson.get('contextual_surprise', 'N/A')}")
        print(f"  Rule score: {jefferson.get('rule_score', 'N/A')}")
        print(f"  ML score: {jefferson.get('ml_score', 'N/A')}")
        print(f"  Final score: {jefferson.get('final_score', 'N/A')}")
        
        if 'final_score' in jefferson and pd.notna(jefferson['final_score']):
            jefferson_rank = (gdf['final_score'] > jefferson['final_score']).sum() + 1
            print(f"  Rank: {jefferson_rank} out of {len(gdf)}")
    else:
        print(f"\n=== JEFFERSON MARKET DEBUG - {step_name.upper()} ===")
        print("  ❌ Jefferson Market NOT FOUND!")

def main():
    parser = argparse.ArgumentParser(description="Jink Landmark Pruner")
    parser.add_argument('--config', default='configs/default.yaml', help='Path to config file')
    args = parser.parse_args()
    
    config = load_config(args.config)
    
    landmarks_path = os.path.abspath(config['data_paths']['landmarks'])
    pluto_path = os.path.abspath(config['data_paths'].get('pluto')) if config['data_paths'].get('pluto') else None
    streets_path = os.path.abspath(config['data_paths'].get('streets')) if config['data_paths'].get('streets') else None
    
    main_steps = ['Loading Data', 'Integrating Pedestrians', 'Feature Engineering', 'Rule Scoring', 'ML Scoring', 'Selection', 'Validation', 'Saving']
    main_progress = tqdm(main_steps, desc="Pipeline Progress", unit="step")
    
    # Step 1: Load and preprocess
    main_progress.set_description("Loading landmark data...")
    gdf = main_loader(config, landmarks_path, pluto_path, streets_path)
    debug_jefferson_market(gdf, "After Data Loading")
    main_progress.update(1)
    
    # Step 2: Integrate pedestrian data
    main_progress.set_description("Integrating pedestrian data...")
    gdf = integrate_pedestrians(gdf, config, api_token=None)
    debug_jefferson_market(gdf, "After Pedestrian Integration")
    main_progress.update(1)
    
    # Check for Empire State Building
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
    
    # Step 3: Feature engineering
    main_progress.set_description("Engineering features...")
    gdf = main_engineer(gdf, config)
    debug_jefferson_market(gdf, "After Feature Engineering")
    main_progress.update(1)
    
    # Debug output
    print("\nDEBUG: Contextual Features")
    print(f"Height surprise range: {gdf['height_surprise_r300'].min():.2f} - {gdf['height_surprise_r300'].max():.2f}")
    print(f"Year surprise range: {gdf['year_surprise_r300'].min():.2f} - {gdf['year_surprise_r300'].max():.2f}")
    
    empire_mask = get_empire_state_mask(gdf)
    if empire_mask.any():
        empire = gdf[empire_mask].iloc[0]
        print(f"CORRECT Empire State contextual features:")
        print(f"  Name: {empire['build_nme']}")
        print(f"  Height surprise: {empire['height_surprise_r300']}")
        print(f"  Year surprise: {empire['year_surprise_r300']}")
        print(f"  Material rarity: {empire.get('material_rarity', 'N/A')}")
    
    # Step 4: Rule-based scoring
    main_progress.set_description("Computing rule-based scores...")
    gdf = main_scorer(gdf, config)
    debug_jefferson_market(gdf, "After Rule-Based Scoring")
    main_progress.update(1)
    
    # Step 5: ML scoring
    main_progress.set_description("Training ML model and scoring...")
    gdf = main_ml_model(gdf, config)
    debug_jefferson_market(gdf, "After ML Scoring")
    main_progress.update(1)
    
    # Debug Empire State results
    empire_mask = get_empire_state_mask(gdf)
    if empire_mask.any():
        empire = gdf[empire_mask].iloc[0]
        empire_rank = (gdf['final_score'] > empire['final_score']).sum() + 1
        print(f"\nEmpire State FINAL RESULT: Score {empire['final_score']:.1f}, Rank {empire_rank}")
    
    print("\nTop 10 buildings after ML:")
    top_10 = gdf.nlargest(10, 'final_score')
    for i, (_, building) in enumerate(top_10.iterrows(), 1):
        print(f"{i}. {building['build_nme']} - {building['final_score']:.1f}")
    
    # Final check before ranking output
    jefferson_check = gdf[gdf['build_nme'].str.contains('Jefferson', case=False, na=False)]
    if len(jefferson_check) > 0:
        jefferson = jefferson_check.iloc[0]
        jefferson_rank = (gdf['final_score'] > jefferson['final_score']).sum() + 1
        print(f"\nFINAL JEFFERSON MARKET STATUS:")
        print(f"  Score: {jefferson['final_score']:.1f}")
        print(f"  Rank: {jefferson_rank} out of {len(gdf)}")
        print(f"  Score breakdown:")
        print(f"    Rule score: {jefferson.get('rule_score', 'N/A')}")
        print(f"    ML score: {jefferson.get('ml_score', 'N/A')}")
        print(f"    Popularity: {jefferson.get('popularity', 'N/A')}")
        print(f"    Height surprise: {jefferson.get('height_surprise_r300', 'N/A')}")
    else:
        print("Jefferson Market Courthouse not found in full dataset!")
    
    # Step 6: Ranking (no pruning)
    main_progress.set_description("Ranking buildings by final score...")
    selected_gdf = gdf.sort_values('final_score', ascending=False).reset_index(drop=True)
    main_progress.update(1)
    
    # Step 7: Validation
    main_progress.set_description("Validating results...")
    main_validate(gdf, selected_gdf, config)
    main_progress.update(1)
    
    # Step 8: Saving
    main_progress.set_description("Saving outputs...")
    output_gdf = selected_gdf.sort_values('final_score', ascending=False).reset_index(drop=True)
    output_file = config['output']['file']

    wgs84_crs = config['crs']['wgs84']
    try:
        geojson_gdf = output_gdf.to_crs(wgs84_crs)
    except Exception as exc:
        logger.warning(f"Failed to reproject to {wgs84_crs}: {exc}. Exporting in current CRS.")
        geojson_gdf = output_gdf

    categorical_cols = geojson_gdf.select_dtypes(include="category").columns
    if len(categorical_cols) > 0:
        geojson_gdf[categorical_cols] = geojson_gdf[categorical_cols].astype(str)

    csv_df = pd.DataFrame(geojson_gdf.drop(columns=['geometry'], errors='ignore'))
    if 'geometry' in geojson_gdf.columns:
        csv_df['geometry'] = geojson_gdf.geometry.apply(lambda geom: geom.wkt if hasattr(geom, 'wkt') else geom)

    csv_df.to_csv(output_file, index=False)

    if isinstance(geojson_gdf, gpd.GeoDataFrame) and 'geometry' in geojson_gdf.columns and geojson_gdf.geometry.notna().any():
        geojson_gdf.to_file(output_file.replace('.csv', '.geojson'), driver='GeoJSON')
    else:
        logger.warning("No geometry column found; skipping GeoJSON export.")
    main_progress.update(1)
    
    main_progress.close()
    logger.info(f"Saved {len(selected_gdf)} buildings to {output_file}")
    print(f"✅ Pipeline complete! Saved {len(selected_gdf)} buildings.")

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    main()
