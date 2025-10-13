import geopandas as gpd
import pandas as pd
import numpy as np
from shapely.geometry import Point
import os 

def merge_pluto(landmarks_gdf, pluto_path, log):
    """
    Merge NYC MapPLUTO parcel data into landmarks dataset.
    Adds contextual rarity: height ratio, lot area rank, and year anomaly.
    """
    cache_path = os.path.join(os.path.dirname(pluto_path), "pluto_cache.gpkg")

    # Try cached GeoPackage
    if os.path.exists(cache_path):
        log.info(f"Using cached PLUTO GeoPackage: {cache_path}")
        pluto = gpd.read_file(cache_path)
    else:
        log.info(f"Loading MapPLUTO from {pluto_path}")
        pluto = gpd.read_file(pluto_path)
        log.info(f"Loaded {len(pluto)} PLUTO parcels")
        pluto.to_file(cache_path, driver="GPKG")
        log.info(f"Cached PLUTO GeoDataFrame → {cache_path}")

    try:
        log.info(f"Loading MapPLUTO from {pluto_path}")
        log.info(f"Loaded {len(pluto)} PLUTO parcels")

        # Ensure landmarks_gdf is GeoDataFrame
        if not isinstance(landmarks_gdf, gpd.GeoDataFrame):
            if "geometry" in landmarks_gdf.columns:
                landmarks_gdf = gpd.GeoDataFrame(
                    landmarks_gdf, geometry="geometry", crs="EPSG:4326"
                )
                log.info("Converted landmarks DataFrame to GeoDataFrame (EPSG:4326)")
            elif {"longitude", "latitude"} <= set(landmarks_gdf.columns):
                landmarks_gdf["geometry"] = landmarks_gdf.apply(
                    lambda r: Point(float(r["longitude"]), float(r["latitude"])), axis=1
                )
                landmarks_gdf = gpd.GeoDataFrame(
                    landmarks_gdf, geometry="geometry", crs="EPSG:4326"
                )
                log.warning("Reconstructed geometry from longitude/latitude columns")
            else:
                raise ValueError("Landmarks DataFrame has no geometry information")

        # Drop any join residue
        for col in ["index_right", "index_left"]:
            if col in landmarks_gdf.columns:
                landmarks_gdf = landmarks_gdf.drop(columns=[col])
            if col in pluto.columns:
                pluto = pluto.drop(columns=[col])

        # Normalize PLUTO columns
        pluto = pluto.rename(columns={c.lower(): c for c in pluto.columns})
        for col in ["YearBuilt", "NumFloors", "LotArea"]:
            if col not in pluto.columns:
                pluto[col] = np.nan
                log.warning(f"PLUTO missing column {col}")

        pluto = pluto[["geometry", "YearBuilt", "NumFloors", "LotArea"]]

        # Use projected CRS for accurate distance joins
        target_crs = "EPSG:2263"  # NYC State Plane (feet)
        pluto = pluto.to_crs(target_crs)
        landmarks_gdf = landmarks_gdf.to_crs(target_crs)

        # Spatial join (nearest parcel per landmark)
        landmarks_gdf = gpd.sjoin_nearest(
            landmarks_gdf,
            pluto,
            how="left",
            distance_col="join_dist",
        )

        log.info("Spatial join complete; computing contextual metrics")

        # Derived contextual indicators
        landmarks_gdf["height_ratio"] = (
            landmarks_gdf["NumFloors"] / landmarks_gdf["NumFloors"].median()
        ).fillna(1.0)

        landmarks_gdf["lot_rarity"] = (
            1.0 / landmarks_gdf["LotArea"].rank(pct=True)
        ).fillna(0.5)

        landmarks_gdf["year_anomaly"] = (
            (landmarks_gdf["YearBuilt"] - landmarks_gdf["YearBuilt"].mean())
            / landmarks_gdf["YearBuilt"].std()
        ).fillna(0.0)

        # Weighted contextual composite
        ctx = np.tanh(
            0.4 * landmarks_gdf["height_ratio"]
            + 0.3 * landmarks_gdf["lot_rarity"]
            + 0.3 * (1 - np.abs(landmarks_gdf["year_anomaly"]) / 3)
        )
        landmarks_gdf["contextual_score"] = (ctx - ctx.min()) / (ctx.max() - ctx.min())

        log.info("Contextual enrichment complete")

        # Reproject back to geographic CRS for consistency
        landmarks_gdf = landmarks_gdf.to_crs("EPSG:4326")

        return landmarks_gdf

    except Exception as e:
        log.error(f"PLUTO merge failed: {e}")
        return landmarks_gdf
