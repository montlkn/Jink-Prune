import geopandas as gpd
import pandas as pd
from shapely.geometry import Point
from shapely.ops import unary_union
import numpy as np

def link_adjacent_buildings(gdf, log, dist_threshold=20):
    """
    Phase 8: adjacency and sub-building linking.
    Groups nearby buildings into complexes and selects a representative.
    """
    if not isinstance(gdf, gpd.GeoDataFrame):
        log.error("Input must be a GeoDataFrame with geometry.")
        return gdf, pd.DataFrame()

    gdf = gdf.copy()
    gdf = gdf[gdf.geometry.notna()]
    gdf = gdf.set_crs("EPSG:4326", allow_override=True)

    log.info("Linking adjacent buildings into complexes")

    # --- prepare projected CRS for distance computation ---
    gdf_proj = gdf.to_crs("EPSG:2263")  # NYC State Plane (ft)
    centroids = gdf_proj.geometry.centroid
    gdf_proj["cx"], gdf_proj["cy"] = centroids.x, centroids.y

    # --- step 1: same PLUTO lot id if available ---
    lot_field = None
    for f in ["BBL", "bbl", "Lot", "lot", "lot_id"]:
        if f in gdf_proj.columns:
            lot_field = f
            break

    if lot_field:
        gdf_proj["complex_id"] = gdf_proj[lot_field].astype(str)
        log.info(f"Using existing lot field '{lot_field}' for complex grouping")
    else:
        gdf_proj["complex_id"] = None
        log.info("No lot field found; using spatial proximity clustering")

        # --- step 2: proximity clustering by distance threshold ---
        from sklearn.neighbors import BallTree

        coords = np.radians(np.c_[gdf.geometry.y, gdf.geometry.x])
        tree = BallTree(coords, metric="haversine")
        groups = []
        used = set()

        for i in range(len(gdf)):
            if i in used:
                continue
            idx = tree.query_radius(coords[i : i + 1], r=dist_threshold / 6371000.0)[0]
            group_id = f"auto_{i}"
            for j in idx:
                used.add(j)
                groups.append((j, group_id))
        clusters = pd.DataFrame(groups, columns=["_idx", "complex_id"])
        gdf_proj = gdf_proj.reset_index().merge(clusters, left_index=True, right_on="_idx", how="left")
        gdf_proj.drop(columns=["_idx"], inplace=True)

    # --- step 3: pick representatives and sub-buildings ---
    reps = []
    subs = []
    for cid, grp in gdf_proj.groupby("complex_id", dropna=False):
        if grp.empty:
            continue
        rep = grp.sort_values("weighted_score" if "weighted_score" in grp.columns else "final_score",
                              ascending=False).iloc[0]
        reps.append(rep)
        if len(grp) > 1:
            sub = grp.drop(rep.name)
            subs.append(sub)

    rep_df = gpd.GeoDataFrame(pd.DataFrame(reps), geometry="geometry", crs="EPSG:4326")
    sub_df = gpd.GeoDataFrame(pd.concat(subs) if subs else pd.DataFrame(columns=gdf_proj.columns),
                              geometry="geometry", crs="EPSG:4326")

    log.info(f"Formed {len(rep_df)} representative complexes and {len(sub_df)} sub-buildings.")
    return rep_df, sub_df
