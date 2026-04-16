"""
playback_engine.py — Dataset querying and timestamp remapping engine for demo mode.
Replaces live ML inference with real historical dataset matching.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

import pandas as pd

import data_loader
from solar_demo import compute_demo_solar, SUITABILITY_MAP

logger = logging.getLogger(__name__)

# Available years in the dataset
VALID_YEARS = [2016, 2017]


def _parse_timestamp(timestamp_str: str) -> pd.Timestamp:
    """Safely parse incoming timestamp to UTC Pandas Timestamp."""
    try:
        t = pd.to_datetime(timestamp_str, utc=True)
        return t
    except Exception:
        return pd.Timestamp(datetime.now(timezone.utc))


def _remap_timestamp(requested_ts: pd.Timestamp) -> tuple[pd.Timestamp, str]:
    """
    If requested year is outside 2016-2017, remap to 2017 or 2016.
    Returns (remapped_ts, strategy_used).
    """
    if requested_ts.year in VALID_YEARS:
        return requested_ts, "exact_year"

    # Strategy 1: Attempt 2017 map
    try:
        mapped_2017 = requested_ts.replace(year=2017)
        return mapped_2017, "remapped_to_2017"
    except ValueError:
        pass # Leap year mapping failure (Feb 29)

    # Strategy 2: Attempt 2016 map (Leap year safe)
    try:
        mapped_2016 = requested_ts.replace(year=2016)
        return mapped_2016, "remapped_to_2016"
    except ValueError:
        pass
        
    return requested_ts, "failed_remap"


def _get_historical_record(building_id: str, ts: pd.Timestamp) -> tuple[pd.Series | None, str]:
    """
    Retrieve the historical record from the loaded multi-index dataset.
    Returns (record, lookup_method).
    """
    if data_loader.historical_dataset is None:
        logger.error("Historical dataset not loaded!")
        return None, "dataset_offline"
        
    df = data_loader.historical_dataset

    # Verify building exists in index First level
    if building_id not in df.index.levels[0]:
        return None, "building_not_found"

    # Get the sub-dataframe for just this building
    try:
        b_df = df.loc[building_id]
    except KeyError:
        return None, "building_not_found"

    # 1. Exact Match Check
    if ts in b_df.index:
        return b_df.loc[ts], "exact_match"

    # 2. Nearest Match Fallback
    # Pandas get_indexer method='nearest' finds closest valid timestamp
    nearest_idx = b_df.index.get_indexer([ts], method="nearest")[0]
    
    if nearest_idx == -1:
        return None, "no_data_for_building"
        
    nearest_ts = b_df.index[nearest_idx]
    return b_df.iloc[nearest_idx], f"nearest_fallback_({nearest_ts.strftime('%Y-%m-%d %H:%M')})"


def _format_uncertainty(demand: float) -> tuple[float, float, float]:
    """Generate realistic ±5% demo conformal prediction interval."""
    width = demand * 0.10  # 10% total width
    width = max(width, 2.0) # Floor of at least 2kWh variance
    lower = max(0.0, demand - (width / 2))
    upper = demand + (width / 2)
    return lower, upper, width

def predict_demand(building_id: str, timestamp_str: str, weather: dict) -> dict[str, Any]:
    """Dataset-backed demand retrieval (API Interface matches ML predictor)."""
    req_ts = _parse_timestamp(timestamp_str)
    search_ts, remap_method = _remap_timestamp(req_ts)
    
    record, lookup_match_type = _get_historical_record(building_id, search_ts)
    
    if record is None:
        # Fallback return
        return {
            "building_id": building_id,
            "demand_prediction": 10.0,
            "bayes_lower": 8.0, "bayes_upper": 12.0, "uncertainty_width": 4.0,
            "requested_timestamp": req_ts.isoformat(),
            "matched_timestamp": None,
            "lookup_method": f"FAILED ({lookup_match_type})",
            "source": "demo_fallback"
        }
        
    # Valid Record handling
    demand = float(record.get("electricity_consumption", 20.0))
    if pd.isna(demand): demand = 20.0
    demand = max(0.0, round(demand, 2))
    
    lower, upper, width = _format_uncertainty(demand)
    
    return {
        "building_id": building_id,
        "demand_prediction": demand,
        "ann_prediction": demand, # To preserve existing UI displays
        "xgb_prediction": demand,
        "bayes_lower": round(lower, 2),
        "bayes_upper": round(upper, 2),
        "uncertainty_width": round(width, 2),
        "requested_timestamp": req_ts.isoformat(),
        "matched_timestamp": record.name.isoformat() if hasattr(record, "name") else search_ts.isoformat(),
        "lookup_method": f"{remap_method} -> {lookup_match_type}",
        "source": "dataset_playback"
    }


def predict_solar(building_id: str, timestamp_str: str, weather: dict, solar_weather: dict) -> dict[str, Any]:
    """Dataset-backed solar retrieval (API Interface matches ML predictor)."""
    req_ts = _parse_timestamp(timestamp_str)
    search_ts, remap_method = _remap_timestamp(req_ts)
    record, lookup_match_type = _get_historical_record(building_id, search_ts)
    
    if record is None:
        return {
            "building_id": building_id,
            "solar_prediction": 0.0,
            "requested_timestamp": req_ts.isoformat(),
            "matched_timestamp": None,
            "lookup_method": f"FAILED ({lookup_match_type})",
            "source": "demo_fallback"
        }

    # Derive fields from dataset if available, fallback to incoming solar_weather request
    sqm = float(record.get("sqm", 500.0))
    usage = str(record.get("primaryspaceusage", "Other"))
    
    ghi = record.get("solar_ghi")
    if pd.isna(ghi): ghi = solar_weather.get("solar_ghi", 0.0)
    
    is_daytime = record.get("is_daytime")
    if pd.isna(is_daytime): is_daytime = solar_weather.get("is_daytime", 0)
    
    # Force exact 0 solar if it's strictly night hours, overriding slider inputs
    local_hour = req_ts.hour
    is_strictly_night = (local_hour < 6 or local_hour > 19)
    if is_strictly_night:
        solar_kwh, cov_area, suit = 0.0, float(sqm * 0.7 * SUITABILITY_MAP.get(usage, 0.5)), SUITABILITY_MAP.get(usage, 0.5)
    else:
        # Process Synthetic DEMO Solar Logic
        solar_kwh, cov_area, suit = compute_demo_solar(sqm, usage, ghi, is_daytime)
        
    return {
        "building_id": building_id,
        "solar_prediction": solar_kwh,
        "covered_roof_area_m2": cov_area,
        "suitability": suit,
        "requested_timestamp": req_ts.isoformat(),
        "matched_timestamp": record.name.isoformat() if hasattr(record, "name") else search_ts.isoformat(),
        "lookup_method": f"{remap_method} -> {lookup_match_type}",
        "source": "dataset_playback_synthetic"
    }


def predict_batch(site_id: str, timestamp_str: str, weather: dict, solar_weather: dict) -> list[dict[str, Any]]:
    """Runs batch playback for all buildings in an entire site simultaneously."""
    b_registry = data_loader.building_registry
    
    # Filter to requested site
    site_bids = [b for b, data in b_registry.items() if data.get("site_id") == site_id]
    
    req_ts = _parse_timestamp(timestamp_str)
    search_ts, remap_method = _remap_timestamp(req_ts)
    
    results = []
    
    # Iterate dynamically. A true dataset engine might use bulk vectorized pandas 
    # lookups, but iteration is fine for 150-300 buildings per site locally.
    for bid in site_bids:
        record, match_type = _get_historical_record(bid, search_ts)
        
        if record is None:
            continue
            
        demand = float(record.get("electricity_consumption", 20.0))
        if pd.isna(demand): demand = 20.0
        demand = max(0.0, round(demand, 2))
        lower, upper, width = _format_uncertainty(demand)
        
        # Solar
        sqm = float(record.get("sqm", 500.0))
        usage = str(record.get("primaryspaceusage", "Other"))
        ghi = record.get("solar_ghi")
        if pd.isna(ghi): ghi = solar_weather.get("solar_ghi", 0.0)
        is_daytime = record.get("is_daytime")
        if pd.isna(is_daytime): is_daytime = solar_weather.get("is_daytime", 0)
        # Force exact 0 solar if it's strictly night hours
        local_hour = req_ts.hour
        is_strictly_night = (local_hour < 6 or local_hour > 19)
        if is_strictly_night:
            solar_kwh, cov_area, suit = 0.0, float(sqm * 0.7 * SUITABILITY_MAP.get(usage, 0.5)), SUITABILITY_MAP.get(usage, 0.5)
        else:
            solar_kwh, cov_area, suit = compute_demo_solar(sqm, usage, ghi, is_daytime)
        
        matched_dt = record.name.isoformat() if hasattr(record, "name") else search_ts.isoformat()

        results.append({
            "building_id": bid,
            "demand_prediction": demand,
            "ann_prediction": demand,
            "xgb_prediction": demand,
            "solar_prediction": solar_kwh,
            "covered_roof_area_m2": cov_area,
            "suitability": suit,
            "net_energy": round(demand - solar_kwh, 2),
            "bayes_lower": round(lower, 2),
            "bayes_upper": round(upper, 2),
            "uncertainty_width": round(width, 2),
            "requested_timestamp": req_ts.isoformat(),
            "matched_timestamp": matched_dt,
            "lookup_method": f"{remap_method} -> {match_type}",
            "source": "dataset_playback"
        })
        
    return results
