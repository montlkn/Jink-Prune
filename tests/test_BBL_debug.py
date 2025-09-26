#!/usr/bin/env python3
"""
Debug why your processed CSV doesn't have BBL column
"""

import pandas as pd
import geopandas as gpd
import sys
import os

# Add your project path so we can import your data_loader
sys.path.append(r'E:\jink_pruner\src')
from data_loader import load_landmarks

print("🔍 DEBUG: Where does BBL column disappear?")
print("="*60)

# Step 1: Check raw data
print("📁 Step 1: Raw landmarks data")
raw_df = pd.read_csv(r'E:\jink_pruner\data\raw\Individual_Landmark_and_Historic_District_Building_Database_20250918.csv')
print(f"   Rows: {len(raw_df):,}")
print(f"   Has BBL column: {'BBL' in raw_df.columns}")
print(f"   Sample BBLs: {list(raw_df['BBL'].head())}")

# Step 2: Check after load_landmarks function  
print(f"\n📁 Step 2: After load_landmarks function")
try:
    gdf = load_landmarks(
        r'E:\jink_pruner\data\raw\Individual_Landmark_and_Historic_District_Building_Database_20250918.csv',
        sample_n=100  # Small sample for testing
    )
    print(f"   Rows: {len(gdf):,}")
    print(f"   Has BBL column: {'BBL' in gdf.columns}")
    print(f"   Columns: {list(gdf.columns)}")
    if 'BBL' in gdf.columns:
        print(f"   Sample BBLs: {list(gdf['BBL'].head())}")
    
except Exception as e:
    print(f"❌ Error in load_landmarks: {e}")

# Step 3: Check your processed file
print(f"\n📁 Step 3: Your processed file")
if os.path.exists(r'E:\jink_pruner\data\processed\walk_optimized_landmarks.csv'):
    processed_df = pd.read_csv(r'E:\jink_pruner\data\processed\walk_optimized_landmarks.csv')
    print(f"   Rows: {len(processed_df):,}")
    print(f"   Has BBL column: {'BBL' in processed_df.columns}")
    print(f"   Columns: {list(processed_df.columns)}")
else:
    print("   File not found!")

print(f"\n💡 CONCLUSION:")
print(f"   If Step 2 has BBL but Step 3 doesn't, the issue is in your main.py")
print(f"   If Step 2 doesn't have BBL, the issue is in load_landmarks function")