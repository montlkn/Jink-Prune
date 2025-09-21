import pytest
import sys
import os
# Add src/ to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))
from data_loader import load_landmarks

# Path to your real landmarks CSV (update if different)
LANDMARKS_PATH = r'E:\jink_pruner\data\raw\Individual_Landmark_and_Historic_District_Building_Database_20250918.csv'

def test_load_landmarks():
    """Test loading and sampling 1,000 rows from the real landmarks CSV."""
    # Ensure the file exists
    if not os.path.exists(LANDMARKS_PATH):
        pytest.skip(f"Landmarks CSV not found at {LANDMARKS_PATH}; skipping test.")
    
    # Load with sampling
    gdf = load_landmarks(LANDMARKS_PATH, sample_n=1000)
    
    # Check row count
    assert len(gdf) <= 1000, f"Expected up to 1000 rows, got {len(gdf)}"
    assert len(gdf) > 0, "No rows loaded; check CSV path or data"
    
    # Check expected columns
    expected_cols = ['des_addres', 'build_year', 'style_prim', 'arch_build', 'mat_prim', 'build_type', 'geometry']
    for col in expected_cols:
        assert col in gdf.columns, f"Missing column: {col}"
    
    # Check geometry validity
    invalid_geoms = gdf[~gdf.geometry.is_valid].shape[0]
    assert invalid_geoms == 0, f"Found {invalid_geoms} invalid geometries"
    
    # Check build_year is numeric and reasonable
    assert gdf['build_year'].dtype in [int, float], "build_year should be numeric"
    assert gdf['build_year'].between(1800, 2025).all(), "build_year out of reasonable range"
    
    # Check landmark flags
    assert 'is_historic_district' in gdf.columns, "Missing is_historic_district"
    assert 'is_individual_landmark' in gdf.columns, "Missing is_individual_landmark"

def test_load_no_sampling():
    """Test loading without sampling (full dataset, but limited checks)."""
    if not os.path.exists(LANDMARKS_PATH):
        pytest.skip(f"Landmarks CSV not found at {LANDMARKS_PATH}; skipping test.")
    
    gdf = load_landmarks(LANDMARKS_PATH)  # No sampling
    assert len(gdf) > 1000, f"Expected full dataset (>1000 rows), got {len(gdf)}"
    assert 'geometry' in gdf.columns, "Missing geometry column"