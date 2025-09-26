import logging
import os
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from typing import Dict
from sklearn.preprocessing import QuantileTransformer  # Add to imports

logger = logging.getLogger(__name__)

def check_icon_recall(gdf: gpd.GeoDataFrame, selected: gpd.GeoDataFrame) -> tuple:
    """Check recall of iconic landmarks."""
    iconic_list = [
        'Empire State Building', 'Chrysler Building', 'Woolworth Building', 'Flatiron Building',
        'Guggenheim Museum', 'Rockefeller Center', 'Statue of Liberty', 'Brooklyn Bridge',
        'Grand Central Terminal', 'One World Trade Center', "St. Patrick's Cathedral",
        'Seagram Building', 'Museum of Modern Art', 'Whitney Museum', 'Hearst Tower',
        'TWA Terminal', 'New York City Hall', 'Trinity Church', 'New York Public Library',
        'Summit One Vanderbilt', 'General Electric Building'
    ]
    
    all_names_lower = gdf['build_nme'].astype(str).str.lower()
    all_addrs_lower = gdf['des_addres'].astype(str).str.lower()
    selected_names_lower = selected['build_nme'].astype(str).str.lower()
    selected_addrs_lower = selected['des_addres'].astype(str).str.lower()
    iconic_list_lower = [name.lower() for name in iconic_list]
    
    selected_icons_count = (
        selected_names_lower.str.contains('|'.join(iconic_list_lower), na=False) |
        selected_addrs_lower.str.contains('|'.join(iconic_list_lower), na=False)
    ).sum()
    total_icons_count = (
        all_names_lower.str.contains('|'.join(iconic_list_lower), na=False) |
        all_addrs_lower.str.contains('|'.join(iconic_list_lower), na=False)
    ).sum()
    
    recall = selected_icons_count / total_icons_count if total_icons_count > 0 else 0.0
    
    missing = []
    for name in iconic_list:
        if not (
            all_names_lower.str.contains(name.lower(), na=False).any() or
            all_addrs_lower.str.contains(name.lower(), na=False).any()
        ):
            missing.append(name)

    logger.info(f"Icon recall: {recall:.2f} ({selected_icons_count}/{total_icons_count})")
    if missing:
        logger.warning(f"Missing icons in dataset: {missing}")
    return recall, selected_icons_count, total_icons_count

def main_validate(gdf: gpd.GeoDataFrame, selected: gpd.GeoDataFrame, config: Dict) -> Dict:
    """Main validation pipeline."""
    score_std = selected['final_score'].std()
    top_10 = selected.nlargest(10, 'final_score')
    top_10_spread = top_10['final_score'].max() - top_10['final_score'].min()
    logger.info(f"Score std: {score_std:.2f}, Top-10 spread: {top_10_spread:.2f}")
    
    recall, selected_icons, total_icons = check_icon_recall(gdf, selected)
   
    # Transform scores for even distribution (quantile for uniform spread)
    qt = QuantileTransformer(output_distribution='normal')  # Or 'uniform' for flat
    selected['transformed_score'] = qt.fit_transform(selected[['final_score']]) * 100  # Scale to 0-100
   
    # --- START: FIX ---
    # Define the output directory and ensure it exists
    output_dir = 'data/processed'
    os.makedirs(output_dir, exist_ok=True) 

    # Plotting score distribution
    plt.figure(figsize=(12, 8))
    selected['final_score'].hist(bins=30, alpha=0.7, label='Final Score')
    plt.title('Distribution of Final Scores')
    plt.xlabel('Score')
    plt.ylabel('Count')
    plt.legend()
    plt.savefig(os.path.join(output_dir, 'score_distribution.png')) # Use savefig
    plt.close()
    
    # Plotting Age vs. Score
    plt.figure(figsize=(12, 8))
    plt.scatter(selected['build_year'], selected['final_score'], alpha=0.5)
    plt.title('Age vs. Final Score')
    plt.xlabel('Build Year')
    plt.ylabel('Final Score')
    plt.savefig(os.path.join(output_dir, 'age_vs_score.png')) # Use savefig
    plt.close()
    
    # Plotting Height vs. Score
    if 'NumFloors' in selected.columns:
        plt.figure(figsize=(12, 8))
        plt.scatter(selected['NumFloors'], selected['final_score'], alpha=0.5)
        plt.title('Height vs. Final Score')
        plt.xlabel('NumFloors')
        plt.ylabel('Final Score')
        plt.savefig(os.path.join(output_dir, 'height_vs_score.png')) # Use savefig
        plt.close()
    # --- END: FIX ---
    
    return {
        'score_std': score_std,
        'top_10_spread': top_10_spread,
        'icon_recall': recall,
        'selected_icons': selected_icons,
        'total_icons': total_icons
    }