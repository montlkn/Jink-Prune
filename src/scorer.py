import numpy as np
import pandas as pd
import polars as pl

def rarity_weight(series: pl.Series) -> pl.Series:
    """Compute rarity weighting (inverse frequency)."""
    if series is None or series.null_count() == len(series):
        return pl.Series("inv_freq", [1.0] * len(series))

    vc = series.value_counts()
    name_col = vc.columns[0]
    count_col = vc.columns[1] if len(vc.columns) > 1 else "counts"
    vc = vc.with_columns((1.0 / vc[count_col].cast(pl.Float64)).alias("inv_freq"))
    joined = series.to_frame().join(vc, left_on=series.name, right_on=name_col, how="left")
    return joined["inv_freq"].fill_null(1.0)


def score_buildings(df: pd.DataFrame, cfg, log):
    """Score buildings based on age, rarity, and contextual cues (Phase 6)."""
    log.info("Scoring buildings")

    geometry_backup = df.get("geometry")
    drop_cols = [c for c in df.columns if "geometry" in c.lower()]
    if drop_cols:
        df = df.drop(columns=drop_cols, errors="ignore")
        log.warning(f"Dropping non-numeric/object columns before Polars conversion: {drop_cols}")

    # normalize year
    if "circa_num" in df.columns:
        df["circa_num"] = (
            df["circa_num"]
            .astype(str)
            .str.replace(r"[^0-9]", "", regex=True)
            .replace("", np.nan)
            .astype(float)
        )

    pl_df = pl.from_pandas(df)

    # --- AGE ---
    if "circa_num" in pl_df.columns and pl_df["circa_num"].drop_nulls().len() > 0:
        mean_age = pl_df["circa_num"].mean()
        std_age = pl_df["circa_num"].std() or 1.0
        age_score = ((mean_age - pl_df["circa_num"]) / std_age).clip(min=0)
    else:
        age_score = pl.Series("age_score", [0.5] * len(pl_df))

    # --- RARITY ---
    mat_rarity = rarity_weight(pl_df["mat_combo"]) if "mat_combo" in pl_df.columns else pl.Series("mat_rarity", [1.0] * len(pl_df))
    style_rarity = rarity_weight(pl_df["style_combo"]) if "style_combo" in pl_df.columns else pl.Series("style_rarity", [1.0] * len(pl_df))

    # --- CONTEXT ---
    height_score = (pl_df["height_est"] / (pl_df["height_est"].max() or 1.0)).fill_nan(0.5) if "height_est" in pl_df.columns else pl.Series("height_score", [0.5] * len(pl_df))
    area_score = (pl_df["context_area"] / (pl_df["context_area"].max() or 1.0)).fill_nan(0.5) if "context_area" in pl_df.columns else pl.Series("area_score", [0.5] * len(pl_df))
    context_score = (0.6 * height_score + 0.4 * area_score).fill_nan(0.5)

    # --- PLUTO CONTEXT ---
    pluto_context = pl.from_pandas(df[["contextual_score"]])["contextual_score"].fill_nan(0.5) if "contextual_score" in df.columns else pl.Series("contextual_score", [0.5] * len(pl_df))

    # --- COMPOSITE SCORE ---
    final_score = (
        0.3 * mat_rarity +
        0.15 * style_rarity +
        0.2 * age_score +
        0.15 * context_score +
        0.2 * pluto_context
    )

    pl_df = pl_df.with_columns([
        mat_rarity.alias("mat_rarity"),
        style_rarity.alias("style_rarity"),
        age_score.alias("age_score"),
        context_score.alias("context_score"),
        pluto_context.alias("pluto_context"),
        final_score.alias("final_score"),
    ])

    out_df = pl_df.to_pandas()
    if geometry_backup is not None:
        out_df["geometry"] = geometry_backup

    # --- ICONIC BOOST (config-driven) ---
    boost_cfg = cfg.get("iconic_boost", {})
    if boost_cfg.get("enabled", False):
        weight = boost_cfg.get("weight", 1.5)
        keywords = [kw.lower() for kw in boost_cfg.get("keywords", [])]
        out_df["iconic_bonus"] = out_df["build_nme"].astype(str).str.lower().apply(
            lambda x: weight if any(k in x for k in keywords) else 1.0
        )
        out_df["final_score"] *= out_df["iconic_bonus"]
        log.info(f"Applied iconic landmark boost using {len(keywords)} keywords (x{weight})")

    avg = out_df["final_score"].mean(skipna=True)
    log.info(f"Scored {len(out_df)} buildings (avg score: {avg:.3f}) [Phase 6 composite scoring]")
    return out_df
