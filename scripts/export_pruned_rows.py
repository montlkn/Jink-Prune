"""
Generate a CSV listing the buildings that were filtered out between
the Step 06 source (`data/06_names_enriched.csv`) and the final scored
output (`data/processed/walk_optimized_landmarks.csv`), without relying
on heavy third-party dependencies.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Iterable

BASE_DIR = Path(__file__).resolve().parent.parent
ORIG_PATH = BASE_DIR / "data" / "06_names_enriched.csv"
FINAL_PATH = BASE_DIR / "data" / "processed" / "walk_optimized_landmarks.csv"
OUTPUT_PATH = BASE_DIR / "data" / "processed" / "pruned_buildings.csv"


def _load_csv(path: Path) -> Iterable[Dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            yield row


def _normalize(value: str | None) -> str:
    if value is None:
        return ""
    value = value.strip()
    if value.lower() in {"nan", "none"}:
        return ""
    if value.endswith(".0") and value.replace(".0", "").isdigit():
        return value[:-2]
    return " ".join(value.split()).lower()


KEY_ALIASES = {
    "BBL": ("BBL", "bbl"),
    "des_addres": ("des_addres", "address", "Address", "address_normalized"),
    "build_nme": ("build_nme", "building_name", "name"),
}


def _get_value(row: Dict[str, str], key: str) -> str | None:
    for candidate in KEY_ALIASES.get(key, (key,)):
        if candidate in row and row[candidate] not in (None, ""):
            return row[candidate]
    return None


def _make_key(row: Dict[str, str]) -> str:
    parts = []
    for column in ("BBL", "des_addres", "build_nme"):
        parts.append(_normalize(_get_value(row, column)))
    return "|".join(parts)


def main() -> None:
    final_keys = set()
    final_rows_total = 0
    for row in _load_csv(FINAL_PATH):
        final_rows_total += 1
        final_keys.add(_make_key(row))
    pruned_rows = []

    with ORIG_PATH.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        fieldnames = ["__pruned_reason", "__composite_key"] + reader.fieldnames

        for row in reader:
            key = _make_key(row)
            if key not in final_keys:
                enriched_row = {
                    "__pruned_reason": "Filtered before scoring",
                    "__composite_key": key,
                }
                enriched_row.update(row)
                pruned_rows.append(enriched_row)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(pruned_rows)

    total_original = sum(1 for _ in _load_csv(ORIG_PATH))
    print(f"Original rows: {total_original}")
    print(f"Final rows: {final_rows_total}")
    print(f"Unique keys in final: {len(final_keys)}")
    print(f"Pruned rows written: {len(pruned_rows)} -> {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
