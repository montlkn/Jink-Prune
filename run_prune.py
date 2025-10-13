import time
import yaml
from src.logger import get_logger
from src.data_loader import main_loader
from src.normalizer import normalize
from src.scorer import score_buildings
from src.complex_utils import merge_complexes
from src.selector import select_top
from src.pluto_merge import merge_pluto
from src.spatial_weighting import apply_geographic_weighting
from src.adjacency_linker import link_adjacent_buildings
from src.spatial_weighting import apply_geographic_weighting, apply_rarity_boost, finalize_heritage_index
from src.selector import select_and_export

def main():
    start = time.perf_counter()

    # Load config
    with open("configs/default.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    log = get_logger(cfg.get("logging", {}).get("level", "INFO"))
    log.info("Starting Jink-Prune master pruning pipeline")

    # Data paths
    landmarks_path = cfg["data"]["input_path"]
    pluto_path = cfg["data"].get("pluto_path", "")
    streets_path = cfg["data"].get("streets_path", "")

    # Pipeline
    gdf = main_loader(cfg, landmarks_path, pluto_path, streets_path)
    gdf = normalize(gdf, cfg, log)
    gdf = score_buildings(gdf, cfg, log)
    gdf = merge_complexes(gdf, cfg, log)
    gdf = merge_pluto(gdf, cfg["data"]["pluto_path"], log)
    gdf = apply_geographic_weighting(gdf, log)
    main_df, sub_df = link_adjacent_buildings(gdf, log)
    main_df.to_csv(f"{cfg['data']['output_dir']}/master_prune.csv", index=False)
    sub_df.to_csv(f"{cfg['data']['output_dir']}/subbuildings.csv", index=False)
    gdf = apply_geographic_weighting(gdf, log)
    gdf = apply_rarity_boost(gdf, log)
    gdf = finalize_heritage_index(gdf, log)
    gdf = select_and_export(gdf, cfg, log)
    final, subs = select_top(gdf, cfg, log)

    out_path = f"{cfg['data']['output_dir'].rstrip('/')}/master_prune.csv"
    final.to_csv(out_path, index=False)
    log.info(f"Done. Wrote {len(final)} main buildings and {len(subs)} subbuildings.")
    log.info(f"Total runtime: {time.perf_counter() - start:.2f} seconds")


if __name__ == "__main__":
    main()
