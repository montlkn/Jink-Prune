#!/usr/bin/env python3
"""
Quick PLUTO height debugging script
Tests BBL matching and NumFloors availability
"""

import pandas as pd
import numpy as np
import geopandas as gpd

landmarks_csv_path= r'E:\jink_pruner\data\processed\walk_optimized_landmarks.csv'
pluto_csv_path= r'E:\jink_pruner\data\raw\nyc_mappluto_25v2_1_shp\nyc_mappluto_25v2_1_shp\MapPLUTO.shp'

def debug_pluto_merge(landmarks_csv_path, pluto_csv_path):
    """
    Debug PLUTO merge issues - specifically height data
    """
    print("🔍 PLUTO Height Debug Analysis")
    print("=" * 50)
    
    # Load landmarks
    print(f"📁 Loading landmarks from: {landmarks_csv_path}")
    landmarks_df = pd.read_csv(landmarks_csv_path, low_memory=False)
    print(f"   Loaded {len(landmarks_df):,} landmark rows")
    
    # Load PLUTO (it's a shapefile, not CSV!)
    print(f"📁 Loading PLUTO shapefile from: {pluto_csv_path}")
    pluto_df = gpd.read_file(pluto_csv_path)
    print(f"   Loaded {len(pluto_df):,} PLUTO rows")
    
    print("\n" + "=" * 50)
    print("🔍 BBL FORMAT ANALYSIS")
    print("=" * 50)
    
    # Check BBL columns exist
    landmark_bbl_col = None
    for col in landmarks_df.columns:
        if 'bbl' in col.lower():
            landmark_bbl_col = col
            break
    
    pluto_bbl_col = None  
    for col in pluto_df.columns:
        if 'bbl' in col.lower():
            pluto_bbl_col = col
            break
            
    print(f"🏢 Landmarks BBL column: {landmark_bbl_col}")
    print(f"🏗️ PLUTO BBL column: {pluto_bbl_col}")
    
    if not landmark_bbl_col or not pluto_bbl_col:
        print("❌ ERROR: BBL column not found in one of the datasets!")
        print(f"📋 Landmarks columns: {list(landmarks_df.columns)}")
        print(f"📋 PLUTO columns: {list(pluto_df.columns)}")
        return
    
    # Sample BBL values
    print(f"\n📊 Landmarks BBL samples:")
    print(f"   Type: {landmarks_df[landmark_bbl_col].dtype}")
    print(f"   Sample values: {list(landmarks_df[landmark_bbl_col].head())}")
    print(f"   Null count: {landmarks_df[landmark_bbl_col].isnull().sum():,}")
    
    print(f"\n📊 PLUTO BBL samples:")  
    print(f"   Type: {pluto_df[pluto_bbl_col].dtype}")
    print(f"   Sample values: {list(pluto_df[pluto_bbl_col].head())}")
    print(f"   Null count: {pluto_df[pluto_bbl_col].isnull().sum():,}")
    
    print("\n" + "=" * 50)
    print("🔍 HEIGHT DATA ANALYSIS") 
    print("=" * 50)
    
    # Check for height/floors columns in PLUTO
    height_cols = []
    for col in pluto_df.columns:
        if any(keyword in col.lower() for keyword in ['floor', 'height', 'story', 'stories', 'numfloors']):
            height_cols.append(col)
    
    print(f"🏢 Potential height columns in PLUTO: {height_cols}")
    
    for col in height_cols:
        print(f"\n📊 {col} analysis:")
        print(f"   Type: {pluto_df[col].dtype}")
        print(f"   Non-null count: {pluto_df[col].notna().sum():,}")
        print(f"   Value distribution:")
        print(f"   {pluto_df[col].value_counts().head()}")
        
    print("\n" + "=" * 50)
    print("🔍 MERGE TEST")
    print("=" * 50)
    
    # Test the actual merge
    landmarks_clean = landmarks_df[landmarks_df[landmark_bbl_col].notna()].copy()
    pluto_clean = pluto_df[pluto_df[pluto_bbl_col].notna()].copy()
    
    # Convert BBL to same type for merge
    landmarks_clean[landmark_bbl_col] = landmarks_clean[landmark_bbl_col].astype(str).str.strip()
    pluto_clean[pluto_bbl_col] = pluto_clean[pluto_bbl_col].astype(str).str.strip()
    
    print(f"🧹 Clean landmarks: {len(landmarks_clean):,}")
    print(f"🧹 Clean PLUTO: {len(pluto_clean):,}")
    
    # Test merge
    merge_test = landmarks_clean.merge(
        pluto_clean, 
        left_on=landmark_bbl_col, 
        right_on=pluto_bbl_col, 
        how='inner'
    )
    
    print(f"🔗 Successful BBL matches: {len(merge_test):,}")
    print(f"📊 Match rate: {len(merge_test) / len(landmarks_clean) * 100:.1f}%")
    
    # Check height data in merged results
    if height_cols and len(merge_test) > 0:
        print(f"\n🏢 Height data in merged results:")
        for col in height_cols:
            if col in merge_test.columns:
                non_null = merge_test[col].notna().sum()
                print(f"   {col}: {non_null:,} non-null values ({non_null/len(merge_test)*100:.1f}%)")
                
    # Show some mismatched BBLs for debugging
    landmarks_bbls = set(landmarks_clean[landmark_bbl_col])
    pluto_bbls = set(pluto_clean[pluto_bbl_col])
    
    no_match = landmarks_bbls - pluto_bbls
    print(f"\n❌ Sample BBLs that don't match:")
    print(f"   {list(no_match)[:5]}")
    
    print("\n" + "=" * 50)
    print("✅ DEBUG COMPLETE")
    print("=" * 50)

if __name__ == "__main__":
    debug_pluto_merge(landmarks_csv_path, pluto_csv_path)