#!/usr/bin/env python3
"""
Analyze the height distribution in your existing processed CSV
"""

import pandas as pd
import numpy as np

def analyze_existing_csv():
    print("Building Height Analysis - Existing CSV")
    print("="*50)
    
    # Load your processed data
    df = pd.read_csv(r'E:\jink_pruner\data\processed\walk_optimized_landmarks.csv')
    print(f"Total buildings: {len(df):,}")
    
    # Height distribution analysis
    print(f"\nNumFloors Statistics:")
    print(f"  Mean: {df['NumFloors'].mean():.1f}")
    print(f"  Median: {df['NumFloors'].median():.1f}")
    print(f"  Min: {df['NumFloors'].min():.0f}")
    print(f"  Max: {df['NumFloors'].max():.0f}")
    print(f"  Standard deviation: {df['NumFloors'].std():.1f}")
    
    # Height categories
    print(f"\nHeight Distribution:")
    height_bins = [
        (0, 2, "0-2 floors (very low)"),
        (3, 5, "3-5 floors (low-rise)"), 
        (6, 10, "6-10 floors (mid-rise)"),
        (11, 20, "11-20 floors (high-rise)"),
        (21, 999, "21+ floors (skyscrapers)")
    ]
    
    for low, high, label in height_bins:
        mask = (df['NumFloors'] >= low) & (df['NumFloors'] <= high)
        count = mask.sum()
        pct = count / len(df) * 100
        print(f"  {label}: {count:,} buildings ({pct:.1f}%)")
    
    # Check for default values
    default_5 = (df['NumFloors'] == 5.0).sum()
    print(f"\nExactly 5 floors: {default_5:,} buildings ({default_5/len(df)*100:.1f}%)")
    
    # Most common floor counts
    print(f"\nMost common floor counts:")
    floor_counts = df['NumFloors'].value_counts().head(10)
    for floors, count in floor_counts.items():
        pct = count / len(df) * 100
        print(f"  {floors:.0f} floors: {count:,} buildings ({pct:.1f}%)")
    
    # Analyze low-rise buildings by type
    low_rise = df[df['NumFloors'] <= 5]
    print(f"\nLow-rise buildings (≤5 floors): {len(low_rise):,}")
    
    if len(low_rise) > 0:
        print(f"\nTop building types in low-rise:")
        for btype in low_rise['build_type'].value_counts().head(8).items():
            print(f"  {btype[0]}: {btype[1]} buildings")
            
        print(f"\nTop architectural styles in low-rise:")
        for style in low_rise['style_prim'].value_counts().head(8).items():
            print(f"  {style[0]}: {style[1]} buildings")
    
    # Sample of interesting low-rise buildings
    print(f"\nSample low-rise buildings with high scores:")
    high_scoring_low = low_rise.nlargest(10, 'final_score')[['des_addres', 'build_nme', 'build_type', 'style_prim', 'NumFloors', 'final_score']]
    print(high_scoring_low.to_string(index=False, max_colwidth=30))
    
    # Correlation analysis
    corr_height_score = df[['NumFloors', 'final_score']].corr().iloc[0,1]
    print(f"\nHeight vs Score correlation: {corr_height_score:.3f}")
    
    print("\n" + "="*50)
    print("CONCLUSIONS:")
    
    very_low_pct = ((df['NumFloors'] >= 0) & (df['NumFloors'] <= 2)).sum() / len(df) * 100
    low_pct = ((df['NumFloors'] >= 3) & (df['NumFloors'] <= 5)).sum() / len(df) * 100
    
    if very_low_pct > 20:
        print(f"• {very_low_pct:.1f}% are 0-2 floors - many rowhouses/small buildings")
        
    if low_pct > 30:
        print(f"• {low_pct:.1f}% are 3-5 floors - typical NYC brownstones/small buildings")
        
    if default_5 > len(df) * 0.3:
        print(f"• {default_5/len(df)*100:.1f}% are exactly 5 floors - possible PLUTO fallback")
    else:
        print("• Height distribution looks natural, not dominated by defaults")
        
    if abs(corr_height_score) < 0.1:
        print("• Height barely correlates with final score - other features matter more")
    elif corr_height_score > 0.2:
        print("• Taller buildings tend to score higher")
    else:
        print("• Shorter buildings tend to score higher - historic gems effect?")

if __name__ == "__main__":
    analyze_existing_csv()