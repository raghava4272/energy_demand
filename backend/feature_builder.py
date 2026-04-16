"""
feature_builder.py — Assembles feature vectors for all three model types.

DEMAND MODEL — 38 features (exact training column order)
─────────────────────────────────────────────────────────
Categorical cols:   building_id, site_id, primaryspaceusage, timezone
Encoding:           OrdinalEncoder fit on train_preprocessed.parquet
ANN scaling:        StandardScaler fit on same training data
XGBoost:            OrdinalEncoded integers only (no StandardScaler)
Target:             electricity_consumption (raw kWh)
Model output:       log1p(kWh) → expm1() to convert back

SOLAR MODEL — 34 features (exact training column order)
──────────────────────────────────────────────────────────
No encoding or scaling — raw numeric features only.
Target:             solar_output_kwh

BAYESIAN META-MODEL — 5 features (for uncertainty intervals)
──────────────────────────────────────────────────────────────
Inputs are the raw kWh predictions from ANN and XGB.
"""

from __future__ import annotations

import json
import logging
import math
import pathlib
import pickle
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────
_BACKEND_DIR = pathlib.Path(__file__).parent
_MODELS_DIR  = _BACKEND_DIR.parent / "models"

# ── Categorical columns (same order as OrdinalEncoder was fit) ────────────
CATEGORICAL_COLS = ["building_id", "site_id", "primaryspaceusage", "timezone"]

# ── Feature columns — exactly as produced by training notebook ────────────
DEMAND_FEATURE_COLS: list[str] = []   # loaded from bdg2_demand_feature_cols.json

# ── Solar feature columns order ───────────────────────────────────────────
SOLAR_FEATURE_COLS: list[str] = [
    "roof_area_m2", "usable_roof_m2", "n_panels",
    "log_sqm", "numberoffloors", "building_age",
    "solar_ghi", "solar_dni", "solar_dhi",
    "solar_log_ghi", "solar_log_dni", "solar_log_dhi",
    "poa_irradiance", "solar_diffuse_ratio", "clearsky_ratio",
    "poa_x_n_panels",
    "nsrdb_temperature", "cell_temperature", "temp_above_stc",
    "nsrdb_wind_speed", "effective_efficiency",
    "cos_zenith", "solar_altitude",
    "hour_sin", "hour_cos", "month_sin", "month_cos",
    "dayofyear", "is_daytime", "is_solar_peak",
    "lat", "lng", "cloudCoverage", "high_cloud",
]  # 34 features

# ── Shared artifacts (loaded at startup) ─────────────────────────────────
_encoder: Any = None   # sklearn OrdinalEncoder
_scaler:  Any = None   # sklearn StandardScaler (ANN only)

# ── Solar / building constants ────────────────────────────────────────────
_PANEL_AREA_M2     = 1.7
_ROOF_FRACTION     = 0.7
_ETA_STC           = 0.20
_BETA_TEMP         = 0.004
_NOCT              = 45.0
_BASE_TEMP         = 18.3
_REFERENCE_YEAR    = 2016

SUITABILITY_MAP: dict[str, float] = {
    "Education": 0.625, "Office": 0.625, "Retail": 0.625,
    "Healthcare": 0.600, "Lodging": 0.500, "Warehouse": 0.650,
    "Residential": 0.250, "Other": 0.400,
    "Entertainment/public assembly": 0.625, "Public services": 0.625,
    "Lodging/residential": 0.375, "Parking": 0.800,
    "Warehouse/storage": 0.650, "Manufacturing/industrial": 0.650,
    "Services": 0.625, "Technology/science": 0.625,
    "Food sales and service": 0.625, "Utility": 0.400,
    "Religious worship": 0.300,
}


# ---------------------------------------------------------------------------
# Init — load encoder & scaler from disk
# ---------------------------------------------------------------------------

def load_demand_artifacts() -> None:
    """Load OrdinalEncoder, StandardScaler, and feature column list from disk."""
    global _encoder, _scaler, DEMAND_FEATURE_COLS

    enc_path    = _MODELS_DIR / "bdg2_demand_encoder.pkl"
    scaler_path = _MODELS_DIR / "bdg2_demand_scaler.pkl"
    cols_path   = _MODELS_DIR / "bdg2_demand_feature_cols.json"

    if enc_path.exists():
        with open(enc_path, "rb") as f:
            _encoder = pickle.load(f)
        logger.info("Loaded OrdinalEncoder from %s", enc_path.name)
    else:
        logger.warning("OrdinalEncoder not found at %s — categorical features will be zeroed", enc_path)

    if scaler_path.exists():
        with open(scaler_path, "rb") as f:
            _scaler = pickle.load(f)
        logger.info("Loaded StandardScaler from %s", scaler_path.name)
    else:
        logger.warning("StandardScaler not found at %s — ANN features will be unscaled", scaler_path)

    if cols_path.exists():
        with open(cols_path) as f:
            DEMAND_FEATURE_COLS.clear()
            DEMAND_FEATURE_COLS.extend(json.load(f))
        logger.info("Loaded %d demand feature cols from %s", len(DEMAND_FEATURE_COLS), cols_path.name)
    else:
        # Fallback: hardcoded 38-feature order matching training notebook
        DEMAND_FEATURE_COLS.clear()
        DEMAND_FEATURE_COLS.extend([
            "building_id", "site_id",
            "airTemperature", "cloudCoverage", "dewTemperature", "precipDepth1HR",
            "seaLvlPressure", "windDirection", "windSpeed",
            "primaryspaceusage", "sqm", "lat", "lng", "timezone",
            "numberoffloors", "yearbuilt",
            "hour", "dayofweek", "month", "dayofyear", "weekofyear", "is_weekend",
            "hour_sin", "hour_cos", "dayofweek_sin", "dayofweek_cos",
            "month_sin", "month_cos",
            "temp_diff", "is_raining", "high_cloud",
            "cooling_degree", "heating_degree",
            "log_sqm", "building_age",
            "cons_lag1", "cons_lag24", "cons_lag168",
        ])
        logger.warning("Using hardcoded 38-feature demand column list")


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _safe(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _encode_categoricals(row: dict) -> dict:
    """Apply OrdinalEncoder to the 4 categorical columns in a single row dict."""
    if _encoder is None:
        return row  # no encoder — leave as-is (will likely fail model)

    cats = [[str(row.get(c, "")) for c in CATEGORICAL_COLS]]
    try:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            encoded = _encoder.transform(cats)[0]
        for i, col in enumerate(CATEGORICAL_COLS):
            row[col] = int(encoded[i])
    except Exception as e:
        logger.warning("OrdinalEncoder transform failed: %s — using 0 for categoricals", e)
        for col in CATEGORICAL_COLS:
            row[col] = 0
    return row


def _cyclical(ts: datetime) -> dict:
    h   = ts.hour
    dw  = ts.weekday()
    mo  = ts.month
    doy = ts.timetuple().tm_yday
    wk  = int(ts.strftime("%W"))
    return {
        "hour":           h,
        "dayofweek":      dw,
        "month":          mo,
        "dayofyear":      doy,
        "weekofyear":     max(1, wk),
        "is_weekend":     int(dw >= 5),
        "hour_sin":       math.sin(2 * math.pi * h / 24),
        "hour_cos":       math.cos(2 * math.pi * h / 24),
        "dayofweek_sin":  math.sin(2 * math.pi * dw / 7),
        "dayofweek_cos":  math.cos(2 * math.pi * dw / 7),
        "month_sin":      math.sin(2 * math.pi * (mo - 1) / 12),
        "month_cos":      math.cos(2 * math.pi * (mo - 1) / 12),
    }


def _derived_weather(air: float, dew: float, precip: float, cloud: float) -> dict:
    return {
        "temp_diff":       air - dew,
        "is_raining":      float(precip > 0),
        "high_cloud":      float(cloud >= 6),
        "cooling_degree":  max(0.0, air - _BASE_TEMP),
        "heating_degree":  max(0.0, _BASE_TEMP - air),
    }


def _solar_geometry(lat: float, lng: float, ts: datetime) -> dict:
    """Approximate solar altitude and cos(zenith)."""
    doy  = ts.timetuple().tm_yday
    hour = ts.hour + ts.minute / 60.0
    B    = 2 * math.pi * (doy - 81) / 365.0
    decl = math.asin(0.3978 * math.sin(B))
    solar_noon_offset = lng / 15.0
    ha   = math.radians(15.0 * (hour + solar_noon_offset - 12.0))
    lat_r = math.radians(lat)
    sin_alt = max(-1.0, min(1.0,
        math.sin(lat_r) * math.sin(decl) +
        math.cos(lat_r) * math.cos(decl) * math.cos(ha)
    ))
    alt = math.degrees(math.asin(sin_alt))
    cos_z = max(0.0, math.cos(math.radians(90.0 - alt)))
    return {"solar_altitude": max(0.0, alt), "cos_zenith": cos_z}


def _solar_derived(ghi, dni, dhi, cos_z, nsrdb_temp, nsrdb_wind, n_panels) -> dict:
    ghi, dni, dhi = max(0.0, ghi), max(0.0, dni), max(0.0, dhi)
    poa  = ghi * cos_z + dhi if cos_z > 0 else dhi
    poa  = max(0.0, poa)
    diff_ratio   = dhi / ghi if ghi > 0 else 0.0
    clearsky     = ghi / 1000.0
    cell_temp    = nsrdb_temp + ((_NOCT - 20.0) / 800.0) * ghi
    t_above_stc  = cell_temp - 25.0
    eff          = max(0.01, min(0.30, _ETA_STC * (1.0 - _BETA_TEMP * t_above_stc)))
    return {
        "solar_log_ghi":        math.log1p(ghi),
        "solar_log_dni":        math.log1p(dni),
        "solar_log_dhi":        math.log1p(dhi),
        "poa_irradiance":       poa,
        "solar_diffuse_ratio":  diff_ratio,
        "clearsky_ratio":       clearsky,
        "poa_x_n_panels":       poa * n_panels,
        "cell_temperature":     cell_temp,
        "temp_above_stc":       t_above_stc,
        "effective_efficiency": eff,
    }


# ---------------------------------------------------------------------------
# Public: Demand features (38 cols) — OrdinalEncoded, unscaled for XGBoost
# ---------------------------------------------------------------------------

def build_demand_features(
    building: dict,
    weather: dict,
    ts: datetime,
    lag: dict,
) -> pd.DataFrame:
    """Return a 1-row DataFrame with the 38 demand model features (OrdinalEncoded)."""
    sqm_val   = _safe(building.get("sqm", 500.0), 500.0)
    floors    = _safe(building.get("numberoffloors", 3.0), 3.0) or 1.0
    yearbuilt = _safe(building.get("yearbuilt", 1990.0), 1990.0) or 1990.0
    mc        = _safe(building.get("mean_consumption", 100.0), 100.0)

    air    = _safe(weather.get("airTemperature", 15.0))
    dew    = _safe(weather.get("dewTemperature", 10.0))
    precip = _safe(weather.get("precipDepth1HR", 0.0))
    cloud  = _safe(weather.get("cloudCoverage", 3.0))

    row = {
        "building_id":       building.get("building_id", ""),
        "site_id":           building.get("site_id", ""),
        "airTemperature":    air,
        "cloudCoverage":     cloud,
        "dewTemperature":    dew,
        "precipDepth1HR":    precip,
        "seaLvlPressure":    _safe(weather.get("seaLvlPressure", 1013.0), 1013.0),
        "windDirection":     _safe(weather.get("windDirection", 180.0)),
        "windSpeed":         _safe(weather.get("windSpeed", 3.0)),
        "primaryspaceusage": building.get("primaryspaceusage", "Other"),
        "sqm":               sqm_val,
        "lat":               _safe(building.get("lat", 0.0)),
        "lng":               _safe(building.get("lng", 0.0)),
        "timezone":          building.get("timezone", "US/Eastern"),
        "numberoffloors":    floors,
        "yearbuilt":         yearbuilt,
        **_cyclical(ts),
        **_derived_weather(air, dew, precip, cloud),
        "log_sqm":           _safe(building.get("log_sqm"), math.log(max(sqm_val, 1.0))),
        "building_age":      _safe(building.get("building_age"), _REFERENCE_YEAR - yearbuilt),
        "cons_lag1":         _safe(lag.get("lag1",   mc), mc),
        "cons_lag24":        _safe(lag.get("lag24",  mc), mc),
        "cons_lag168":       _safe(lag.get("lag168", mc), mc),
    }

    # Apply OrdinalEncoder in-place
    row = _encode_categoricals(row)

    # Select & order columns
    cols = DEMAND_FEATURE_COLS if DEMAND_FEATURE_COLS else list(row.keys())
    df = pd.DataFrame([{c: row.get(c, 0.0) for c in cols}])[cols]

    # Explicit dtype cast to match training notebook
    for c in cols:
        if c in CATEGORICAL_COLS:
            df[c] = df[c].astype("int32")
        else:
            df[c] = df[c].astype("float32")
    return df


def build_demand_features_scaled(
    building: dict,
    weather: dict,
    ts: datetime,
    lag: dict,
) -> np.ndarray:
    """Return a (1, 38) float32 array scaled with StandardScaler — for ANN."""
    X_df = build_demand_features(building, weather, ts, lag)
    if _scaler is not None:
        return _scaler.transform(X_df.astype("float32")).astype(np.float32)
    return X_df.values.astype(np.float32)


# ---------------------------------------------------------------------------
# Public: Solar features (34 cols) — no encoding, no scaling
# ---------------------------------------------------------------------------

def build_solar_features(
    building: dict,
    weather: dict,
    solar_weather: dict,
    ts: datetime,
    lag: dict,
) -> pd.DataFrame:
    """Return a 1-row DataFrame with the 34 solar model features."""
    sqm_val   = _safe(building.get("sqm", 500.0), 500.0)
    floors    = _safe(building.get("numberoffloors", 3.0), 3.0) or 1.0
    yearbuilt = _safe(building.get("yearbuilt", 1990.0), 1990.0) or 1990.0
    lat       = _safe(building.get("lat", 0.0))
    lng       = _safe(building.get("lng", 0.0))
    usage     = building.get("primaryspaceusage", "Other")
    cloud     = _safe(weather.get("cloudCoverage", 3.0))

    suit       = SUITABILITY_MAP.get(usage, 0.5)
    roof_area  = sqm_val * _ROOF_FRACTION
    usable     = roof_area * suit
    n_panels   = max(1.0, usable / _PANEL_AREA_M2)

    ghi        = _safe(solar_weather.get("solar_ghi", 400.0))
    dni        = _safe(solar_weather.get("solar_dni", 300.0))
    dhi        = _safe(solar_weather.get("solar_dhi", 100.0))
    nsrdb_temp = _safe(solar_weather.get("nsrdb_temperature", 15.0))
    nsrdb_wind = _safe(solar_weather.get("nsrdb_wind_speed", 3.0))
    is_daytime = float(_safe(solar_weather.get("is_daytime", 1.0)) > 0)

    geo = _solar_geometry(lat, lng, ts)
    sd  = _solar_derived(ghi, dni, dhi, geo["cos_zenith"], nsrdb_temp, nsrdb_wind, n_panels)

    h   = ts.hour
    mo  = ts.month
    doy = ts.timetuple().tm_yday

    row = {
        "roof_area_m2":         roof_area,
        "usable_roof_m2":       usable,
        "n_panels":             n_panels,
        "log_sqm":              math.log(max(sqm_val, 1.0)),
        "numberoffloors":       floors,
        "building_age":         _REFERENCE_YEAR - yearbuilt,
        "solar_ghi":            ghi,
        "solar_dni":            dni,
        "solar_dhi":            dhi,
        **sd,
        "nsrdb_temperature":    nsrdb_temp,
        "nsrdb_wind_speed":     nsrdb_wind,
        "cos_zenith":           geo["cos_zenith"],
        "solar_altitude":       geo["solar_altitude"],
        "hour_sin":             math.sin(2 * math.pi * h / 24),
        "hour_cos":             math.cos(2 * math.pi * h / 24),
        "month_sin":            math.sin(2 * math.pi * (mo - 1) / 12),
        "month_cos":            math.cos(2 * math.pi * (mo - 1) / 12),
        "dayofyear":            doy,
        "is_daytime":           is_daytime,
        "is_solar_peak":        float(10 <= h <= 15),
        "lat":                  lat,
        "lng":                  lng,
        "cloudCoverage":        cloud,
        "high_cloud":           float(cloud >= 6),
    }

    return pd.DataFrame([row])[SOLAR_FEATURE_COLS]


# ---------------------------------------------------------------------------
# Public: Bayesian meta-model (5 features)
# ---------------------------------------------------------------------------

def build_bayesian_meta(xgb_kwh: float, ann_kwh: float) -> np.ndarray:
    """
    Build the 5-feature meta input for BayesianRidge.

    Matches training notebook exactly:
        xgb_pred, ann_pred, fusion_pred, pred_diff, pred_avg
    All values are in RAW kWh space (not log).
    pred_diff = abs(xgb - ann).
    """
    fusion = 0.55 * ann_kwh + 0.45 * xgb_kwh
    diff   = abs(xgb_kwh - ann_kwh)
    avg    = (xgb_kwh + ann_kwh) / 2.0
    return np.array([[xgb_kwh, ann_kwh, fusion, diff, avg]], dtype=np.float32)


# ---------------------------------------------------------------------------
# Batch builders (vectorised)
# ---------------------------------------------------------------------------

def build_demand_features_batch(buildings, weather, ts) -> pd.DataFrame:
    rows = []
    for b in buildings:
        lag = {"lag1": b.get("lag1", b.get("mean_consumption", 100.0)),
               "lag24": b.get("lag24", b.get("mean_consumption", 100.0)),
               "lag168": b.get("lag168", b.get("mean_consumption", 100.0))}
        rows.append(build_demand_features(b, weather, ts, lag))
    
    df_batch = pd.concat(rows, ignore_index=True)
    # Ensure dtypes are strictly maintained after concat
    for c in df_batch.columns:
        if c in CATEGORICAL_COLS:
            df_batch[c] = df_batch[c].astype("int32")
        else:
            df_batch[c] = df_batch[c].astype("float32")
    return df_batch


def build_solar_features_batch(buildings, weather, solar_weather, ts) -> pd.DataFrame:
    rows = []
    for b in buildings:
        lag = {"lag1": b.get("lag1", b.get("mean_consumption", 100.0)),
               "lag24": b.get("lag24", b.get("mean_consumption", 100.0)),
               "lag168": b.get("lag168", b.get("mean_consumption", 100.0))}
        rows.append(build_solar_features(b, weather, solar_weather, ts, lag))
    return pd.concat(rows, ignore_index=True)


# kept for backward compat — no-op since encoder is now loaded from disk
def init_building_id_codes(building_ids: list[str]) -> None:
    pass
