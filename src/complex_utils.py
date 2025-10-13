import pandas as pd
import polars as pl
from rapidfuzz import fuzz
from shapely import wkt

def normalize_name(name: str) -> str:
    import re
    if pd.isna(name):
        return ""
    return re.sub(r"[^a-z0-9]", "", name.lower().strip())

def get_centroid_coords(wkt_str):
    try:
        geom = wkt.loads(wkt_str)
        c = geom.centroid
        return (c.x, c.y)
    except Exception:
        return (None, None)

def merge_complexes(df, cfg, log):
    """Assign rough complex IDs without full pairwise comparison."""
    if not isinstance(df, pd.DataFrame):
        df = df.to_pandas()

    # Normalize names
    df["name_norm"] = df["build_nme"].apply(normalize_name)

    # Extract coordinates (vectorized)
    coords = df["the_geom"].apply(get_centroid_coords)
    df["lon"] = coords.apply(lambda x: x[0])
    df["lat"] = coords.apply(lambda x: x[1])

    # --- bucket buildings by rounded coordinates ---
    # reduces candidate set dramatically
    df["x_bucket"] = (df["lon"] * 100).round(0)
    df["y_bucket"] = (df["lat"] * 100).round(0)
    df["coord_bucket"] = df["x_bucket"].astype(str) + "_" + df["y_bucket"].astype(str)

    # Group within each bucket by fuzzy name similarity
    complex_ids = []
    current_id = 0
    for _, group in df.groupby("coord_bucket"):
        names = list(group["name_norm"])
        local_ids = [None] * len(group)
        for i, n in enumerate(names):
            if local_ids[i] is not None:
                continue
            current_id += 1
            local_ids[i] = current_id
            for j in range(i + 1, len(names)):
                if fuzz.token_sort_ratio(n, names[j]) > 90:
                    local_ids[j] = current_id
        complex_ids.extend(local_ids)

    df["complex_id"] = complex_ids
    uniq = df["complex_id"].nunique()
    log.info(f"Detected {uniq} unique complexes (fast cluster mode)")
    return df
