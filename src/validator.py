import logging
import os
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from typing import Dict
from sklearn.preprocessing import QuantileTransformer
from scipy import stats

logger = logging.getLogger(__name__)

def get_visualization_data(gdf):
    """Get clean data for visualization with comprehensive diagnostics."""
    if 'is_complex_representative' in gdf.columns:
        viz_data = gdf[gdf['is_complex_representative']].copy()
        
        print(f"Visualization dataset:")
        print(f"  Total buildings in full dataset: {len(gdf)}")
        print(f"  Buildings shown in visualization: {len(viz_data)}")
        
        complex_buildings = gdf[gdf.get('complex_size', 1) > 1]
        if len(complex_buildings) > 0:
            print(f"  Complexes unified: {gdf[gdf.get('is_complex_representative', True) & (gdf.get('complex_size', 1) > 1)].shape[0]}")
            print(f"  Individual buildings in complexes: {len(complex_buildings)}")
        
        print(f"\n=== SCORE QUALITY DIAGNOSTICS ===")
        
        unique_scores = viz_data['final_score'].nunique()
        total_scores = len(viz_data)
        diversity_ratio = unique_scores / total_scores
        print(f"Score diversity: {diversity_ratio:.3f} (should be >0.8)")
        
        score_rounded = np.round(viz_data['final_score'], 1)
        score_counts = score_rounded.value_counts()
        max_cluster = score_counts.iloc[0] if len(score_counts) > 0 else 0
        print(f"Largest score cluster: {max_cluster} buildings with same score")
        
        score_range = viz_data['final_score'].max() - viz_data['final_score'].min()
        print(f"Score range utilized: {score_range:.1f} out of 100")
        
        if diversity_ratio < 0.8:
            print(f"⚠️  WARNING: Low score diversity detected")
        if max_cluster > 10:
            print(f"⚠️  WARNING: Large score clustering detected")
        if score_range < 50:
            print(f"⚠️  WARNING: Limited score range utilization")
        
        return viz_data
    else:
        print("No complex processing detected, using full dataset for visualization")
        return gdf.copy()

def create_advanced_diagnostics(gdf, config: dict):
    """Create comprehensive diagnostic visualizations."""
    
    output_dir = config['output']['diagnostics_dir']
    os.makedirs(output_dir, exist_ok=True)
    
    plt.style.use('default')
    fig, axes = plt.subplots(3, 3, figsize=(20, 16))
    fig.suptitle('Comprehensive Pipeline Diagnostics', fontsize=16)
    
    # 1. Score distribution with kernel density estimate
    axes[0,0].hist(gdf['final_score'], bins=80, alpha=0.7, density=True, color='lightblue', edgecolor='black')
    if len(gdf) > 1 and gdf['final_score'].std() > 0:
        kde_x = np.linspace(gdf['final_score'].min(), gdf['final_score'].max(), 100)
        kde_density = stats.gaussian_kde(gdf['final_score'])(kde_x)
        axes[0,0].plot(kde_x, kde_density, 'r-', linewidth=2, label='KDE Curve')
    axes[0,0].set_title('Score Distribution + Density\n(Spikes = Clustering Issues)')
    axes[0,0].set_xlabel('Final Score')
    axes[0,0].set_ylabel('Density')
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)
    
    # 2. Age vs Score
    valid_age_mask = gdf['build_year'].notna() & gdf['final_score'].notna()
    if valid_age_mask.sum() > 10:
        age_data = gdf[valid_age_mask]
        axes[0,1].scatter(age_data['build_year'], age_data['final_score'], alpha=0.5, s=8, color='steelblue')
        
        try:
            z = np.polyfit(age_data['build_year'], age_data['final_score'], 1)
            p = np.poly1d(z)
            axes[0,1].plot(age_data['build_year'], p(age_data['build_year']), "r--", alpha=0.8, linewidth=2)
            
            slope, intercept, r_value, p_value, std_err = stats.linregress(age_data['build_year'], age_data['final_score'])
            axes[0,1].set_title(f'Age vs Score (R²={r_value**2:.3f})\nSlope: {slope:.3f}/year')
        except:
            axes[0,1].set_title('Age vs Score')
    axes[0,1].set_xlabel('Build Year')
    axes[0,1].set_ylabel('Final Score')
    axes[0,1].grid(True, alpha=0.3)
    
    # 3. Height vs Score
    valid_height_mask = gdf['NumFloors'].notna() & gdf['final_score'].notna()
    if valid_height_mask.sum() > 10:
        height_data = gdf[valid_height_mask]
        axes[0,2].scatter(height_data['NumFloors'], height_data['final_score'], alpha=0.5, s=8, color='green')
        
        try:
            log_floors = np.log1p(height_data['NumFloors'])
            z_log = np.polyfit(log_floors, height_data['final_score'], 1)
            p_log = np.poly1d(z_log)
            x_smooth = np.linspace(height_data['NumFloors'].min(), height_data['NumFloors'].max(), 100)
            axes[0,2].plot(x_smooth, p_log(np.log1p(x_smooth)), "r--", alpha=0.8, linewidth=2, label='Log Trend')
            axes[0,2].legend()
        except:
            pass
    axes[0,2].set_title('Height vs Score (with trend)')
    axes[0,2].set_xlabel('NumFloors')
    axes[0,2].set_ylabel('Final Score')
    axes[0,2].grid(True, alpha=0.3)
    
    # 4. Score clustering analysis
    score_rounded = np.round(gdf['final_score'], 1)
    cluster_counts = score_rounded.value_counts().head(15)
    axes[1,0].bar(range(len(cluster_counts)), cluster_counts.values, color='coral')
    axes[1,0].set_title('Top 15 Score Clusters\n(Height = # buildings with same score)')
    axes[1,0].set_xlabel('Score Rank')
    axes[1,0].set_ylabel('Buildings per Score')
    axes[1,0].grid(True, alpha=0.3)
    
    # 5. Decade distribution
    if 'build_year' in gdf.columns:
        gdf_temp = gdf.copy()
        gdf_temp['decade'] = (gdf_temp['build_year'] // 10) * 10
        decade_counts = gdf_temp['decade'].value_counts().sort_index()
        
        recent_decades = decade_counts.tail(12)
        decades_labels = [f"{int(d)}s" for d in recent_decades.index]
        
        bars = axes[1,1].bar(range(len(recent_decades)), recent_decades.values, color='lightgreen')
        axes[1,1].set_xticks(range(len(recent_decades)))
        axes[1,1].set_xticklabels(decades_labels, rotation=45)
        axes[1,1].set_title('Buildings by Decade\n(Check for 1920s concentration)')
        axes[1,1].set_ylabel('Building Count')
        
        max_count = recent_decades.max()
        for i, (decade, count) in enumerate(recent_decades.items()):
            if 1920 <= decade < 1930 and count > max_count * 0.6:
                bars[i].set_color('red')
        axes[1,1].grid(True, alpha=0.3)
    
    # 6. Style vs Score
    if 'style_prim' in gdf.columns:
        style_scores = gdf.groupby('style_prim')['final_score'].mean().sort_values(ascending=False).head(10)
        axes[1,2].barh(range(len(style_scores)), style_scores.values, color='skyblue')
        axes[1,2].set_yticks(range(len(style_scores)))
        axes[1,2].set_yticklabels([s[:20] + '...' if len(s) > 20 else s for s in style_scores.index])
        axes[1,2].set_title('Top 10 Styles by Avg Score')
        axes[1,2].set_xlabel('Average Score')
        axes[1,2].grid(True, alpha=0.3)
    
    # 7. Residuals analysis
    if valid_age_mask.sum() > 10:
        age_data = gdf[valid_age_mask]
        try:
            z = np.polyfit(age_data['build_year'], age_data['final_score'], 1)
            p = np.poly1d(z)
            predicted_scores = p(age_data['build_year'])
            residuals = age_data['final_score'] - predicted_scores
            
            axes[2,0].scatter(predicted_scores, residuals, alpha=0.5, s=8, color='purple')
            axes[2,0].axhline(y=0, color='r', linestyle='--', alpha=0.8)
            axes[2,0].set_title('Residuals Plot\n(Patterns indicate bias)')
            axes[2,0].set_xlabel('Predicted Score')
            axes[2,0].set_ylabel('Residuals')
            axes[2,0].grid(True, alpha=0.3)
        except:
            axes[2,0].text(0.5, 0.5, 'Insufficient data\nfor residuals analysis', 
                          ha='center', va='center', transform=axes[2,0].transAxes)
    
    # 8. Score vs Height by Era
    if 'build_year' in gdf.columns and 'NumFloors' in gdf.columns:
        gdf_temp = gdf.copy()
        era_bins = config['visualization_eras']['bins']
        era_labels = config['visualization_eras']['labels']
        gdf_temp['era'] = pd.cut(gdf_temp['build_year'], bins=era_bins, labels=era_labels)
        
        colors = ['red', 'blue', 'green', 'orange', 'purple']
        for i, era in enumerate(era_labels):
            era_data = gdf_temp[gdf_temp['era'] == era]
            if len(era_data) > 0:
                axes[2,1].scatter(era_data['NumFloors'], era_data['final_score'], 
                                alpha=0.6, s=6, color=colors[i], label=era)
        
        axes[2,1].set_title('Height vs Score by Era')
        axes[2,1].set_xlabel('NumFloors')
        axes[2,1].set_ylabel('Final Score')
        axes[2,1].legend(fontsize=8)
        axes[2,1].grid(True, alpha=0.3)
    
    # 9. Data quality summary
    axes[2,2].axis('off')
    
    total_buildings = len(gdf)
    unique_scores = gdf['final_score'].nunique()
    score_range = gdf['final_score'].max() - gdf['final_score'].min()
    diversity_ratio = unique_scores / total_buildings
    
    score_counts = np.round(gdf['final_score'], 1).value_counts()
    max_cluster = score_counts.iloc[0] if len(score_counts) > 0 else 0
    
    validation_config = config['validation']
    
    summary_text = f"""DATA QUALITY SUMMARY
    
Total Buildings: {total_buildings:,}
Unique Scores: {unique_scores:,}
Score Diversity: {diversity_ratio:.3f}

Score Range: {score_range:.1f} / 100
Mean Score: {gdf['final_score'].mean():.1f}
Std Dev: {gdf['final_score'].std():.1f}

Largest Cluster: {max_cluster} buildings
Buildings per Era:
  Pre-1900: {len(gdf[gdf['build_year'] < 1900]) if 'build_year' in gdf.columns else 'N/A'}
  1900-1930: {len(gdf[(gdf['build_year'] >= 1900) & (gdf['build_year'] < 1930)]) if 'build_year' in gdf.columns else 'N/A'}
  1930-1960: {len(gdf[(gdf['build_year'] >= 1930) & (gdf['build_year'] < 1960)]) if 'build_year' in gdf.columns else 'N/A'}
  Post-1960: {len(gdf[gdf['build_year'] >= 1960]) if 'build_year' in gdf.columns else 'N/A'}

ISSUES DETECTED:
{'✓ Good score diversity' if diversity_ratio > validation_config['min_diversity_ratio'] else '⚠️ Low score diversity'}
{'✓ Good score range' if score_range > validation_config['min_score_range'] else '⚠️ Limited score range'}
{'✓ No major clustering' if max_cluster < validation_config['max_cluster_size_critical'] else '⚠️ Score clustering detected'}
"""
    
    axes[2,2].text(0.05, 0.95, summary_text, transform=axes[2,2].transAxes, 
                   fontsize=10, verticalalignment='top', fontfamily='monospace',
                   bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'comprehensive_diagnostics.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Comprehensive diagnostics saved to {output_dir}/comprehensive_diagnostics.png")
    
    return diversity_ratio, unique_scores, max_cluster

def check_icon_recall(gdf: gpd.GeoDataFrame, selected: gpd.GeoDataFrame, config: dict) -> tuple:
    """Check recall of iconic landmarks."""
    iconic_list = config.get('iconic_buildings', {}).get('list', [])
    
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
    """Enhanced validation pipeline with advanced diagnostics."""
    
    score_std = selected['final_score'].std()
    top_10 = selected.nlargest(10, 'final_score')
    top_10_spread = top_10['final_score'].max() - top_10['final_score'].min()
    logger.info(f"Score std: {score_std:.2f}, Top-10 spread: {top_10_spread:.2f}")
    
    recall, selected_icons, total_icons = check_icon_recall(gdf, selected, config)
   
    viz_data = get_visualization_data(selected)
    
    diversity_ratio, unique_scores, max_cluster = create_advanced_diagnostics(viz_data, config)
    
    output_dir = config['output']['diagnostics_dir']
    
    plt.figure(figsize=(12, 8))
    viz_data['final_score'].hist(bins=50, alpha=0.7, label='Final Score (Clean)', color='steelblue', edgecolor='black')
    plt.title(f'Distribution of Final Scores (Clean)\n{len(viz_data)} buildings (representatives only)')
    plt.xlabel('Score')
    plt.ylabel('Count')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(output_dir, 'score_distribution.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    validation_config = config['validation']
    quality_config = validation_config['quality_scoring']
    
    print(f"\n=== ENHANCED VALIDATION SUMMARY ===")
    print(f"Buildings in visualization: {len(viz_data)}")
    print(f"Score range: {viz_data['final_score'].min():.1f} - {viz_data['final_score'].max():.1f}")
    print(f"Score diversity ratio: {diversity_ratio:.3f} (target: >{validation_config['min_diversity_ratio']})")
    print(f"Largest score cluster: {max_cluster} buildings")
    print(f"Icon recall: {recall:.2f} ({selected_icons}/{total_icons})")
    
    quality_score = 0
    if diversity_ratio > validation_config['min_diversity_ratio']: 
        quality_score += quality_config['diversity_points']
    if max_cluster < validation_config['max_cluster_size_critical']: 
        quality_score += quality_config['clustering_points']
    if recall > 0.7: 
        quality_score += quality_config['recall_points']
    if top_10_spread > validation_config['top_n_spread_min']: 
        quality_score += quality_config['spread_points']
    
    print(f"\nOVERALL QUALITY SCORE: {quality_score}/100")
    if quality_score >= quality_config['passing_grade']:
        print("✅ Results are reliable and well-distributed")
    elif quality_score >= quality_config['usable_grade']:
        print("⚠️ Results have some issues but are usable")
    else:
        print("❌ Results have significant issues - recommend debugging")
    
    return {
        'score_std': score_std,
        'top_10_spread': top_10_spread,
        'icon_recall': recall,
        'selected_icons': selected_icons,
        'total_icons': total_icons,
        'clean_dataset_size': len(viz_data),
        'full_dataset_size': len(selected),
        'diversity_ratio': diversity_ratio,
        'max_cluster': max_cluster,
        'quality_score': quality_score
    }