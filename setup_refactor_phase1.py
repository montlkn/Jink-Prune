import os
from textwrap import dedent

# --- Folder structure ---
folders = [
    "src",
    "configs",
    "outputs",
]

for folder in folders:
    os.makedirs(folder, exist_ok=True)

# --- __init__.py ---
open("src/__init__.py", "w").close()

# --- logger.py ---
logger_code = dedent("""
    import logging
    import sys

    def get_logger(level="INFO"):
        logger = logging.getLogger("jinkprune")
        if not logger.handlers:
            handler = logging.StreamHandler(sys.stdout)
            fmt = "%(asctime)s | %(levelname)s | %(message)s"
            handler.setFormatter(logging.Formatter(fmt))
            logger.addHandler(handler)
        logger.setLevel(level.upper())
        return logger
""").strip()

with open("src/logger.py", "w") as f:
    f.write(logger_code + "\n")

# --- data_loader.py ---
data_loader_code = dedent("""
    import geopandas as gpd
    import pandas as pd

    def load_data(cfg, log):
        path = cfg["data"]["input_path"]
        log.info(f"Loading data from {path}")

        if path.endswith(".geojson"):
            df = gpd.read_file(path)
        else:
            df = pd.read_csv(path)

        log.info(f"Loaded {len(df)} raw rows")
        return df
""").strip()

with open("src/data_loader.py", "w") as f:
    f.write(data_loader_code + "\n")

# --- other stub modules ---
stubs = {
    "normalizer.py": "def normalize(df, cfg, log):\n    log.info('Normalizing data (placeholder)')\n    return df\n",
    "scorer.py": "def score_buildings(df, cfg, log):\n    log.info('Scoring data (placeholder)')\n    df['final_score'] = 0\n    return df\n",
    "complex_utils.py": "def merge_complexes(df, cfg, log):\n    log.info('Merging complexes (placeholder)')\n    df['complex_id'] = range(len(df))\n    return df\n",
    "selector.py": "def select_top(df, cfg, log):\n    log.info('Selecting top buildings (placeholder)')\n    target = cfg['selection'].get('target_count', 4000)\n    return df.head(target)\n",
}

for name, code in stubs.items():
    with open(f"src/{name}", "w") as f:
        f.write(code)

# --- run_prune.py ---
run_prune_code = dedent("""
    import yaml
    from src.logger import get_logger
    from src.data_loader import load_data
    from src.normalizer import normalize
    from src.scorer import score_buildings
    from src.complex_utils import merge_complexes
    from src.selector import select_top

    def main():
        with open("configs/default.yaml", "r") as f:
            cfg = yaml.safe_load(f)

        log = get_logger(cfg.get("logging", {}).get("level", "INFO"))
        log.info("Starting Jink-Prune master pruning pipeline")

        gdf = load_data(cfg, log)
        gdf = normalize(gdf, cfg, log)
        gdf = score_buildings(gdf, cfg, log)
        gdf = merge_complexes(gdf, cfg, log)
        final = select_top(gdf, cfg, log)

        out_path = f"{cfg['data']['output_dir'].rstrip('/')}/master_prune.csv"
        final.to_csv(out_path, index=False)
        log.info(f"Done. Wrote {len(final)} rows to {out_path}")

    if __name__ == "__main__":
        main()
""").strip()

with open("run_prune.py", "w") as f:
    f.write(run_prune_code + "\n")

# --- default.yaml ---
yaml_text = dedent("""
    data:
      input_path: "data/nyc_landmarks.geojson"
      output_dir: "outputs"
      cache: false

    scoring:
      visual_weight: 0.4
      historical_weight: 0.3
      contextual_weight: 0.3
      iconic_boost: 10

    selection:
      target_count: 4000
      geo_spread_meters: 1000
      min_score_threshold: 0.15

    matching:
      complex_grouping: true
      count_subbuildings: false
      group_field: "complex_id"
      fuzzy_threshold: 0.85

    performance:
      parallel_processing: true
      chunk_size: 10000
      use_vectorized_ops: true

    logging:
      level: "INFO"
      save_report: true
""").strip()

with open("configs/default.yaml", "w") as f:
    f.write(yaml_text + "\n")

print("✅ Phase 1 setup complete.")
print("Run the pipeline with:  python run_prune.py")
