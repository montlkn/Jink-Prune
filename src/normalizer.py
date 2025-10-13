import re
import geopandas as gpd
import pandas as pd
from shapely import wkt
from shapely.geometry import shape
import shapely


def normalize_year(val):
    """Extract numeric year from strings like 'c. 1912' or 'circa 1890'."""
    if pd.isna(val):
        return None
    match = re.search(r"(\d{4})", str(val))
    if match:
        year = int(match.group(1))
        if 1600 < year < 2026:
            return year
    return None


def normalize(df, cfg, log):
    log.info("Normalizing data")

    # Standardize column names to lowercase and safe format
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    # Handle geometries
    if "the_geom" in df.columns:
        try:
            df["geometry"] = df["the_geom"].apply(wkt.loads)
            df = gpd.GeoDataFrame(df, geometry="geometry", crs="EPSG:4326")
        except Exception:
            log.warning("Falling back to shapely shape() parser for geometry")
            df["geometry"] = df["the_geom"].apply(lambda x: shape(eval(x)) if isinstance(x, str) else None)
            df = gpd.GeoDataFrame(df, geometry="geometry", crs="EPSG:4326")

    # Remove invalid geometries quickly (no hang)
    invalid_count = (~df.is_valid).sum()
    if invalid_count > 0:
        log.warning(f"Invalid geometries detected; dropping {invalid_count} invalid rows (fast fallback).")
        df = df[df.is_valid]

    # Normalize key fields
    for col in ["des_addres", "build_nme", "hist_dist"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.title()

    # Clean and normalize year info
    if "circa" in df.columns:
        df["circa_num"] = df["circa"].apply(normalize_year)
    elif "date_low" in df.columns:
        df["circa_num"] = df["date_low"].apply(normalize_year)
    else:
        df["circa_num"] = None

    # Combine materials and styles for rarity later
    df["mat_combo"] = df[["mat_prim", "mat_sec", "mat_third", "mat_four"]].astype(str).agg("_".join, axis=1)
    df["style_combo"] = df[["style_prim", "style_sec"]].astype(str).agg("_".join, axis=1)

    # Drop exact duplicates (address + name)
    if {"des_addres", "build_nme"} <= set(df.columns):
        before = len(df)
        df = df.drop_duplicates(subset=["des_addres", "build_nme"])
        df["build_nme"] = df["build_nme"].fillna("").str.strip().str.lower()
        df["des_addres"] = df["des_addres"].fillna("").str.strip().str.lower()
        df = df.drop_duplicates(subset=["build_nme", "des_addres"])
        log.info(f"Removed {before - len(df)} exact duplicates during normalization")

    return df


def integrate_pluto(df, pluto_path, log):
    """Spatially join PLUTO data (height, area, year built)."""
    if not pluto_path:
        log.warning("No PLUTO path provided; skipping enrichment.")
        return df

    try:
        pluto = gpd.read_file(pluto_path)
        pluto = pluto.to_crs("EPSG:4326")

        cols_to_keep = [
            "BldgArea", "LotArea", "NumBldgs", "NumFloors",
            "YearBuilt", "UnitsRes", "UnitsTotal", "geometry"
        ]
        pluto = pluto[[c for c in cols_to_keep if c in pluto.columns]]

        # Drop invalid geometries to prevent join errors
        invalid_count = (~pluto.is_valid).sum()
        if invalid_count > 0:
            log.warning(f"Dropping {invalid_count} invalid PLUTO geometries before join.")
            pluto = pluto[pluto.is_valid]

        # Spatial join
        log.info("Merging PLUTO attributes...")
        joined = gpd.sjoin(df, pluto, how="left", predicate="intersects")

        # Clean up
        joined["height_est"] = joined["NumFloors"].fillna(1) * 10  # basic height estimate in meters
        joined["context_area"] = joined["LotArea"].fillna(0)
        joined["year_built_est"] = joined["YearBuilt"].fillna(joined["circa_num"])

        log.info("PLUTO integration complete.")
        return joined

    except Exception as e:
        log.warning(f"PLUTO merge failed: {e}")
        return df
