import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point


def rough_borough(x, y):
    if y > 40.85:
        return "Bronx"
    elif y < 40.6 and x < -73.9:
        return "Staten Island"
    elif y < 40.7 and x > -73.95:
        return "Brooklyn"
    elif x > -73.98:
        return "Queens"
    else:
        return "Manhattan"


def apply_geographic_weighting(gdf, log):
    log.info("Applying geographic diversity weighting")

    gdf = gdf[~gdf.geometry.is_empty & gdf.geometry.notnull()].copy()

    try:
        gdf = gdf.to_crs("EPSG:2263")
    except Exception as e:
        log.warning(f"CRS reprojection failed, keeping existing CRS: {e}")

    centroids = gdf.geometry.centroid
    gdf["centroid_x"] = centroids.x
    gdf["centroid_y"] = centroids.y

    gdf = gdf.set_geometry(gdf.geometry).to_crs("EPSG:4326")

    def safe_borough(geom):
        if geom is None or geom.is_empty:
            return "Unknown"
        try:
            c = geom.centroid
            return rough_borough(c.x, c.y)
        except Exception:
            return "Unknown"

    gdf["borough"] = gdf.geometry.apply(safe_borough)

    borough_counts = gdf["borough"].value_counts(normalize=True)
    gdf["borough_weight"] = gdf["borough"].map(lambda b: 1.0 / borough_counts.get(b, 1.0))
    gdf["borough_weight"] = gdf["borough_weight"] / gdf["borough_weight"].max()

    log.info("Geographic weighting applied successfully")
    return gdf


def apply_rarity_boost(gdf, log):
    log.info("Applying rarity amplification by building type")

    col_name = None
    for candidate in ["build_type", "Build_Type"]:
        if candidate in gdf.columns:
            col_name = candidate
            break

    if not col_name:
        log.warning("No build_type column found; skipping rarity weighting.")
        gdf["rarity_weight"] = 1.0
        return gdf

    vc = gdf[col_name].value_counts(normalize=True)
    gdf["rarity_weight"] = gdf[col_name].map(lambda x: 1 / vc.get(x, 0.001))
    gdf["rarity_weight"] = gdf["rarity_weight"] / gdf["rarity_weight"].max()

    log.info(f"Applied rarity amplification for {len(vc)} unique building types")
    return gdf


def finalize_heritage_index(gdf, log):
    log.info("Combining all weights into final heritage index")

    for col in ["contextual_score", "final_score", "borough_weight", "rarity_weight"]:
        if col not in gdf.columns:
            gdf[col] = 1.0

    combo = (
        0.85 * gdf["final_score"]
        + 0.10 * gdf["contextual_score"]
        + 0.05 * gdf["rarity_weight"]
    )
    gdf["heritage_index"] = (combo - combo.min()) / (combo.max() - combo.min())

    log.info("Final heritage index computed")
    return gdf
