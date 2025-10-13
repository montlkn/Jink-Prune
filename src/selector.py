import numpy as np
import pandas as pd
from shapely import wkt
import geopandas as gpd
import pandas as pd
import os

def extract_centroid_from_wkt(wkt_str):
    """Extract centroid (lon, lat) from WKT geometry."""
    try:
        geom = wkt.loads(wkt_str)
        centroid = geom.centroid
        return centroid.x, centroid.y
    except Exception:
        return np.nan, np.nan


def select_top(gdf, cfg, log):
    """Select top buildings based on score and optional geo spread."""
    min_score = cfg.get("selection", {}).get("min_score", 0.15)
    gdf = gdf[gdf["final_score"] >= min_score]
    log.info(f"Filtered {len(gdf)} buildings below score {min_score}")

    # --- Coordinate extraction ---
    if "the_geom" in gdf.columns:
        coords = gdf["the_geom"].apply(extract_centroid_from_wkt)
        gdf["lon"] = coords.apply(lambda x: x[0])
        gdf["lat"] = coords.apply(lambda x: x[1])
        usable = gdf.dropna(subset=["lon", "lat"])
        if usable.empty:
            log.warning("No usable coordinates found; skipping geographic spread filter.")
        else:
            log.info("Applied Shapely centroids for geo spread filter (ready for Phase 4)")
    else:
        log.warning("No 'the_geom' column found; skipping geo filter entirely.")

    # --- Determine deduplication columns safely ---
    possible_names = [
        "Build_Nme", "build_nme", "Building_Name",
        "Des_Addres", "des_addres", "Address"
    ]
    subset_cols = [c for c in possible_names if c in gdf.columns]

    if not subset_cols:
        log.warning("No matching name/address columns found; deduplicating on all columns.")
        result = gdf.drop_duplicates(keep="first")
    else:
        log.info(f"Deduplicating using columns: {subset_cols}")
        result = gdf.drop_duplicates(subset=subset_cols, keep="first")

    log.info(f"Selected top {len(result)} buildings by score only (no geo filter).")

    # --- Dummy complex handling (temporary placeholder) ---
    result["complex_id"] = range(1, len(result) + 1)
    subs = pd.DataFrame(columns=result.columns)
    log.warning("No complex_id found in sub_buildings; skipping subbuilding append.")
    return result, subs

def select_and_export(gdf, cfg, log):
    log.info("Starting Phase 10: Selection and export")

    out_dir = cfg["data"].get("output_dir", "outputs")
    os.makedirs(out_dir, exist_ok=True)

    threshold = cfg["selection"].get("min_score_threshold", 0.15)
    target_count = cfg["selection"].get("target_count", 4000)

    # Filter and rank
    gdf = gdf[gdf["heritage_index"] >= threshold].copy()
    gdf = gdf.sort_values("heritage_index", ascending=False)

    if len(gdf) > target_count:
        gdf = gdf.head(target_count)
        log.info(f"Selected top {len(gdf)} buildings by heritage index (no geo filter).")   
    else:
        log.info(f"Only {len(gdf)} entries above threshold; skipping trim")

    # Output formats
    csv_path = os.path.join(out_dir, "heritage_top.csv")
    geojson_path = os.path.join(out_dir, "heritage_top.geojson")

    gdf.drop(columns=["geometry"], errors="ignore").to_csv(csv_path, index=False)
    gdf.to_file(geojson_path, driver="GeoJSON")

    log.info(f"Exported results to {csv_path} and {geojson_path}")
    return gdf