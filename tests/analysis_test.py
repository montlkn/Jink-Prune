#!/usr/bin/env python3
"""
Analyze MMR effectiveness and spatial patterns with available data
"""

import pandas as pd
import numpy as np
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import DBSCAN
from shapely import wkt

def analyze_geographic_spread(df_path):
    """Analyze geographic distribution and clustering"""
    print("GEOGRAPHIC SPREAD ANALYSIS")
    print("="*50)
    
    df = pd.read_csv(df_path)
    
    # Extract centroids from geometry
    geometries = df['geometry'].apply(wkt.loads)
    coords = []
    
    for geom in geometries:
        try:
            if hasattr(geom, 'centroid'):
                centroid = geom.centroid
                coords.append([centroid.x, centroid.y])
            elif hasattr(geom, 'x'):
                coords.append([geom.x, geom.y])
            else:
                coords.append([0, 0])
        except:
            coords.append([0, 0])
    
    coords = np.array(coords)
    
    # Calculate distances between all buildings
    distances = pdist(coords)
    
    print(f"Distance Statistics:")
    print(f"  Average distance: {np.mean(distances):.0f} meters")
    print(f"  Median distance: {np.median(distances):.0f} meters")
    print(f"  Min distance: {np.min(distances):.0f} meters")
    print(f"  Max distance: {np.max(distances):.0f} meters")
    
    # Analyze clustering
    very_close = np.sum(distances < 100)
    close = np.sum((distances >= 100) & (distances < 500))
    medium = np.sum((distances >= 500) & (distances < 2000))
    far = np.sum(distances >= 2000)
    total_pairs = len(distances)
    
    print(f"\nPair Distance Distribution:")
    print(f"  Very close (<100m): {very_close} pairs ({very_close/total_pairs*100:.1f}%)")
    print(f"  Close (100-500m): {close} pairs ({close/total_pairs*100:.1f}%)")
    print(f"  Medium (0.5-2km): {medium} pairs ({medium/total_pairs*100:.1f}%)")
    print(f"  Far (>2km): {far} pairs ({far/total_pairs*100:.1f}%)")
    
    # DBSCAN clustering analysis
    for eps in [200, 500, 1000]:
        clustering = DBSCAN(eps=eps, min_samples=3).fit(coords)
        n_clusters = len(set(clustering.labels_)) - (1 if -1 in clustering.labels_ else 0)
        n_outliers = list(clustering.labels_).count(-1)
        
        print(f"\nClustering at {eps}m radius:")
        print(f"  Clusters: {n_clusters}")
        print(f"  Isolated buildings: {n_outliers}")
        print(f"  Buildings in clusters: {len(df) - n_outliers}")
        
        if n_clusters > 0:
            # Analyze cluster quality
            df[f'cluster_{eps}'] = clustering.labels_
            clustered = df[df[f'cluster_{eps}'] != -1]
            if len(clustered) > 0:
                cluster_scores = clustered.groupby(f'cluster_{eps}')['final_score'].agg(['mean', 'std', 'count'])
                avg_cluster_score = cluster_scores['mean'].mean()
                isolated_score = df[df[f'cluster_{eps}'] == -1]['final_score'].mean()
                print(f"  Avg score in clusters: {avg_cluster_score:.1f}")
                print(f"  Avg score isolated: {isolated_score:.1f}")

def analyze_building_types_and_styles(df_path):
    """Analyze building type and style distribution"""
    print("\nBUILDING TYPE & STYLE ANALYSIS")
    print("="*50)
    
    df = pd.read_csv(df_path)
    
    # Top building types
    print("Top Building Types:")
    type_counts = df['build_type'].value_counts().head(10)
    for build_type, count in type_counts.items():
        pct = count / len(df) * 100
        avg_score = df[df['build_type'] == build_type]['final_score'].mean()
        print(f"  {build_type}: {count} ({pct:.1f}%) - avg score {avg_score:.1f}")
    
    # Top architectural styles
    print(f"\nTop Architectural Styles:")
    style_counts = df['style_prim'].value_counts().head(10)
    for style, count in style_counts.items():
        pct = count / len(df) * 100
        avg_score = df[df['style_prim'] == style]['final_score'].mean()
        print(f"  {style}: {count} ({pct:.1f}%) - avg score {avg_score:.1f}")

def analyze_spatial_features(df_path):
    """Analyze corner buildings and street patterns"""
    print("\nSPATIAL FEATURES ANALYSIS")
    print("="*50)
    
    df = pd.read_csv(df_path)
    
    # Street prominence analysis
    def classify_street(address):
        if pd.isna(address):
            return 'Unknown'
        address = str(address).lower()
        
        if 'broadway' in address:
            return 'Broadway'
        elif 'fifth avenue' in address or '5th avenue' in address:
            return 'Fifth Avenue'
        elif 'park avenue' in address:
            return 'Park Avenue'
        elif 'madison avenue' in address:
            return 'Madison Avenue'
        elif 'wall street' in address:
            return 'Wall Street'
        elif any(word in address for word in ['avenue', 'ave']):
            return 'Other Avenue'
        elif 'street' in address or 'st' in address:
            return 'Street'
        else:
            return 'Other'
    
    df['street_category'] = df['des_addres'].apply(classify_street)
    
    print("Buildings by Street Type:")
    street_stats = df.groupby('street_category').agg({
        'final_score': ['mean', 'count'],
        'NumFloors': 'mean'
    }).round(1)
    
    for street_type in street_stats.index:
        count = street_stats.loc[street_type, ('final_score', 'count')]
        avg_score = street_stats.loc[street_type, ('final_score', 'mean')]
        avg_floors = street_stats.loc[street_type, ('NumFloors', 'mean')]
        pct = count / len(df) * 100
        print(f"  {street_type}: {count} ({pct:.1f}%) - score {avg_score:.1f}, floors {avg_floors:.1f}")

def analyze_score_patterns(df_path):
    """Analyze scoring patterns and potential improvements"""
    print("\nSCORE PATTERN ANALYSIS")
    print("="*50)
    
    df = pd.read_csv(df_path)
    
    # Score distribution
    print(f"Score Statistics:")
    print(f"  Mean: {df['final_score'].mean():.1f}")
    print(f"  Median: {df['final_score'].median():.1f}")
    print(f"  Std Dev: {df['final_score'].std():.1f}")
    print(f"  Range: {df['final_score'].min():.1f} - {df['final_score'].max():.1f}")
    
    # Score ranges
    high_score = (df['final_score'] >= 80).sum()
    medium_score = ((df['final_score'] >= 60) & (df['final_score'] < 80)).sum()
    low_score = (df['final_score'] < 60).sum()
    
    print(f"\nScore Distribution:")
    print(f"  High (≥80): {high_score} ({high_score/len(df)*100:.1f}%)")
    print(f"  Medium (60-79): {medium_score} ({medium_score/len(df)*100:.1f}%)")
    print(f"  Low (<60): {low_score} ({low_score/len(df)*100:.1f}%)")
    
    # Age vs score correlation
    age_score_corr = df[['build_year', 'final_score']].corr().iloc[0,1]
    height_score_corr = df[['NumFloors', 'final_score']].corr().iloc[0,1]
    
    print(f"\nFeature Correlations with Score:")
    print(f"  Age correlation: {age_score_corr:.3f}")
    print(f"  Height correlation: {height_score_corr:.3f}")
    
    # Top scoring buildings
    print(f"\nTop 10 Scoring Buildings:")
    top_buildings = df.nlargest(10, 'final_score')[['des_addres', 'build_nme', 'build_type', 'style_prim', 'final_score', 'NumFloors']]
    for _, building in top_buildings.iterrows():
        print(f"  {building['final_score']:.1f}: {building['des_addres']} - {building['build_nme']} ({building['build_type']}, {building['style_prim']})")

def main():
    csv_path = r'E:\jink_pruner\data\processed\walk_optimized_landmarks.csv'
    
    try:
        analyze_geographic_spread(csv_path)
        analyze_building_types_and_styles(csv_path)
        analyze_spatial_features(csv_path)
        analyze_score_patterns(csv_path)
        
        print("\n" + "="*50)
        print("RECOMMENDATIONS:")
        print("="*50)
        print("Based on current analysis:")
        print("1. Check geographic clustering - are buildings too concentrated?")
        print("2. Review building type distribution - too many row houses?")
        print("3. Assess street prominence scoring effectiveness")
        print("4. Consider score distribution - good spread vs clustering?")
        print("5. Validate top-scoring buildings make sense for walking tours")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()