"""
data_loader.py — Loads parquet files, builds building / site registries and historical playback data.

Strategy
--------
• Reads all dataset parquets (train/val/test) for the active 5 sites.
• Selects only the essential columns required for demo playback (electricity, solar logic inputs).
• Filters to the five sites with the most buildings:
      Rat (282), Hog (152), Lamb (145), Fox (135), Bull (123) = 837 total.
• Exposes a global `historical_dataset` DataFrame indexed by [building_id, timestamp] for fast lookup.
• Builds building & site dictionaries required by GIS and frontend initialization.
"""

from __future__ import annotations

import logging
import pathlib
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR  = pathlib.Path(__file__).parent.parent   # project root
DATA_DIR  = BASE_DIR / "data"

# ── Target sites ──────────────────────────────────────────────────────────────
TOP5_SITES: list[str] = ["Rat", "Hog", "Lamb", "Fox", "Bull"]

# ── Columns to pull from parquet ──────────────────────────────────────────────
# We only need metadata columns once, but we need time-series columns for playback querying.
_LOAD_COLS = [
    "timestamp", "building_id", "site_id", 
    "lat", "lng", "sqm", "numberoffloors", "yearbuilt",
    "primaryspaceusage", "timezone", "building_age", "log_sqm",
    "electricity_consumption",    # Target for demand
    "solar_ghi", "solar_dni", "solar_dhi",  # Logic inputs for mock solar
    "is_daytime",
]

# ---------------------------------------------------------------------------
# Public registry containers (populated by load_all_data)
# ---------------------------------------------------------------------------
building_registry:  dict[str, dict[str, Any]] = {}
site_registry:      dict[str, dict[str, Any]] = {}
historical_dataset: pd.DataFrame | None = None

# Raw DataFrame exposed for gis_utils.build_gis_registries() in main.py
_raw_df: pd.DataFrame | None = None


def _safe_float(val, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if np.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _load_parquet_file(path: pathlib.Path) -> pd.DataFrame:
    """Load a single parquet file keeping only the required columns."""
    existing = [c for c in _LOAD_COLS
                if c in pd.read_parquet(path, engine="pyarrow").columns]
    
    # Also attempt to grab standard datetime column if 'timestamp' is missing
    df = pd.read_parquet(path, columns=existing, engine="pyarrow")
    return df


def _load_and_filter() -> pd.DataFrame:
    """
    Load all parquet files, concatenate, filter to TOP5 sites.
    """
    preferred = ["test_full.parquet", "val_full.parquet", "train_full.parquet"]
    search_dirs = [
        DATA_DIR,
        DATA_DIR / "solar_data",
        DATA_DIR / "energy_demand_data",
    ]
    frames: list[pd.DataFrame] = []

    for fname in preferred:
        fpath = None
        for d in search_dirs:
            candidate = d / fname
            if candidate.exists():
                fpath = candidate
                break
            alt = d / fname.replace("_full", "_preprocessed")
            if alt.exists():
                fpath = alt
                break
            alt2 = d / fname.replace("_full", "")
            if alt2.exists():
                fpath = alt2
                break
        if fpath is None:
            continue
            
        logger.info("Reading %s …", fpath.name)
        try:
            df = _load_parquet_file(fpath)
            if "site_id" in df.columns:
                df = df[df["site_id"].isin(TOP5_SITES)]
            frames.append(df)
            logger.info("  → %d rows after site filter", len(df))
        except Exception as exc:
            logger.warning("Could not load %s: %s", fname, exc)

    if not frames:
        raise RuntimeError(
            f"No parquet files found in {DATA_DIR}."
        )

    combined = pd.concat(frames, ignore_index=True)

    # Keep rows with valid coordinates
    combined = combined.dropna(subset=["lat", "lng", "sqm"])

    if "timestamp" in combined.columns:
        combined["timestamp"] = pd.to_datetime(combined["timestamp"], utc=True)
        # Sort and remove explicit duplicate timestamp/building combos
        combined = combined.drop_duplicates(subset=["building_id", "timestamp"])
        combined = combined.sort_values(["building_id", "timestamp"])

    return combined


def load_all_data() -> tuple[dict[str, dict], dict[str, dict]]:
    """
    Main entry point called from the FastAPI lifespan.
    """
    global _raw_df, historical_dataset
    
    df = _load_and_filter()
    _raw_df = df  
    
    # ── Create Optimized Historical Dataset Index ────────────────────────────
    # For O(1) time complexity lookups in the Playback Engine demo logic
    # Set multi-level index on building and specific UTC timestamp
    if "timestamp" in df.columns:
        logger.info("Building historical multi-index engine data structure...")
        indexed_df = df.set_index(["building_id", "timestamp"])
        historical_dataset = indexed_df.sort_index()
    else:
        logger.error("Dataset missing critical 'timestamp' column.")

    # ── Take last non-null row per building for registry ────────────────────
    last = (
        df.groupby("building_id")
        .last()
        .reset_index()
    )

    building_registry.clear()
    for _, row in last.iterrows():
        bid = str(row["building_id"])
        sid = str(row.get("site_id", "")) if pd.notna(row.get("site_id")) else ""
        if sid not in TOP5_SITES:
            continue

        sqm_val      = _safe_float(row.get("sqm"), 500.0)
        floors_val   = _safe_float(row.get("numberoffloors"), 3.0) or 1.0
        yearbuilt    = _safe_float(row.get("yearbuilt"), 1990.0)
        b_age        = _safe_float(row.get("building_age"), 2024.0 - yearbuilt)
        log_sqm_val  = _safe_float(row.get("log_sqm"), float(np.log(max(sqm_val, 1.0))))
        
        building_registry[bid] = {
            "building_id":        bid,
            "site_id":            sid,
            "lat":                _safe_float(row.get("lat"), 0.0),
            "lng":                _safe_float(row.get("lng"), 0.0),
            "sqm":                sqm_val,
            "numberoffloors":     floors_val,
            "yearbuilt":          yearbuilt,
            "primaryspaceusage":  str(row.get("primaryspaceusage", "Other")) 
                                    if pd.notna(row.get("primaryspaceusage")) else "Other",
            "timezone":           str(row.get("timezone", "UTC")) 
                                    if pd.notna(row.get("timezone")) else "UTC",
            "building_age":       b_age,
            "log_sqm":            log_sqm_val,
        }

    # ── Build site registry ────────────────────────────────────────────────
    site_registry.clear()
    for bid, bdata in building_registry.items():
        sid = bdata["site_id"]
        if sid not in site_registry:
            site_registry[sid] = {
                "site_id":        sid,
                "buildings":      [],
                "lats":           [],
                "lngs":           [],
                "building_count": 0,
            }
        site_registry[sid]["buildings"].append(bid)
        site_registry[sid]["lats"].append(bdata["lat"])
        site_registry[sid]["lngs"].append(bdata["lng"])

    for sd in site_registry.values():
        sd["lat"]            = float(np.mean(sd["lats"]))
        sd["lng"]            = float(np.mean(sd["lngs"]))
        sd["building_count"] = len(sd["buildings"])
        del sd["lats"], sd["lngs"]

    logger.info("Registry complete: %d sites, %d buildings", len(site_registry), len(building_registry))
    logger.info("Sites loaded: %s", list(site_registry.keys()))

    return building_registry, site_registry
