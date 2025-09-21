# At top of src/ml_model.py
import logging
import numpy as np
import pandas as pd
import geopandas as gpd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from typing import Optional, Dict  # Add Dict

logger = logging.getLogger(__name__)

def train_xgboost(gdf: gpd.GeoDataFrame, feature_cols: list, label_col: Optional[str] = None) -> Optional[XGBRegressor]:
    """Train XGBoost if labels provided; else return None."""
    if label_col and label_col in gdf.columns:
        X = gdf[feature_cols].fillna(0)
        y = gdf[label_col].fillna(0)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        model = XGBRegressor(n_estimators=200, max_depth=6, random_state=42)
        model.fit(X_scaled, y)
        logger.info("Trained XGBoost model.")
        return model
    logger.warning("No label column provided; skipping XGBoost.")
    return None

def apply_isolation_forest(gdf: gpd.GeoDataFrame, feature_cols: list, contamination: float = 0.05) -> gpd.GeoDataFrame:
    """Apply IsolationForest for anomaly-based scoring."""
    X = gdf[feature_cols].fillna(0)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    iso = IsolationForest(contamination=contamination, random_state=42, n_estimators=200)
    iso.fit(X_scaled)
    anomaly_scores = iso.decision_function(X_scaled)
    gdf['anomaly_score'] = (anomaly_scores - anomaly_scores.min()) / (anomaly_scores.max() - anomaly_scores.min()) * 100
    logger.info("Applied IsolationForest for anomaly scoring.")
    return gdf

def main_ml_model(gdf: gpd.GeoDataFrame, config: Dict) -> gpd.GeoDataFrame:
    """Apply ML scoring (XGBoost if labels; else IsolationForest)."""
    feature_cols = [
        'build_year', 'NumFloors', 'material_score', 'architect_score',
        'contextual_surprise', 'neighbor_count_r300', 'is_individual_landmark',
        'is_historic_district'
    ]
    feature_cols = [col for col in feature_cols if col in gdf.columns]
    
    # Try XGBoost if labels exist (e.g., proxy like Wikipedia views)
    model = train_xgboost(gdf, feature_cols, config.get('ml', {}).get('label_proxy'))
    if model:
        X = gdf[feature_cols].fillna(0)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        gdf['ml_score'] = model.predict(X_scaled) * 100
    else:
        gdf = apply_isolation_forest(gdf, feature_cols, config.get('ml', {}).get('contamination', 0.05))
        gdf['ml_score'] = gdf['anomaly_score']
    
    # Blend with rule-based score
    gdf['final_score'] = 0.7 * gdf['rule_score'] + 0.3 * gdf['ml_score']
    logger.info(f"Final score range: {gdf['final_score'].min():.1f} - {gdf['final_score'].max():.1f}")
    return gdf