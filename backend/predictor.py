"""
Workflow (demand)
-----------------
1. Build 38-feature demand vector via feature_builder
   • ANN:  features are OrdinalEncoded + StandardScaler scaled
   • XGB:  features are OrdinalEncoded only (no scaling)
2. ANN  → log1p(kWh)  → ann_kwh  = expm1(output)
3. XGB  → log1p(kWh)  → xgb_kwh  = expm1(output)
4. demand_kwh = ann_kwh (ANN-only as requested)
5. Bayesian meta-model → 80 % CI in kWh space (uses ANN, XGB and original fusion for uncertainty)

Workflow (solar)
----------------
1. Build 34 raw numeric solar features (no encoding, no scaling)
2. XGB solar → direct kWh output
3. covered_roof_area = sqm * suitability

All float outputs are rounded to 2 d.p.
"""

from __future__ import annotations

import logging
import math
from datetime import datetime, timezone
from typing import Any

import numpy as np

from data_loader import building_registry, get_lag_data, site_registry
from feature_builder import (
    DEMAND_FEATURE_COLS,
    SOLAR_FEATURE_COLS,
    build_bayesian_meta,
    build_demand_features,
    build_demand_features_scaled,
    build_demand_features_batch,
    build_solar_features,
    build_solar_features_batch,
    load_demand_artifacts,
)
from model_loader import get_models

logger = logging.getLogger(__name__)

# ── Load OrdinalEncoder + StandardScaler at module import ─────────────────────
load_demand_artifacts()

# ── Constants ─────────────────────────────────────────────────────────────────
_Z80 = 1.282          # z-score for 80 % CI
_MAX_STD_LOG = 2.0    # cap on Bayesian std to prevent extreme CI

# ── Solar suitability map ─────────────────────────────────────────────────────
SUITABILITY_MAP: dict[str, float] = {
    "Education":                    0.625,
    "Office":                       0.625,
    "Retail":                       0.625,
    "Healthcare":                   0.600,
    "Lodging":                      0.500,
    "Warehouse":                    0.650,
    "Residential":                  0.250,
    "Other":                        0.400,
    "Entertainment/public assembly": 0.625,
    "Public services":              0.625,
    "Lodging/residential":          0.375,
    "Parking":                      0.800,
    "Warehouse/storage":            0.650,
    "Manufacturing/industrial":     0.650,
    "Services":                     0.625,
    "Technology/science":           0.625,
    "Food sales and service":       0.625,
    "Utility":                      0.400,
    "Religious worship":            0.300,
}

_DEFAULT_SUITABILITY = 0.5


def _r2(v: float) -> float:
    """Round to 2 decimal places."""
    return round(float(v), 2)


def _safe_exp(x: float) -> float:
    """exp() with overflow guard → clip at e^50."""
    return math.exp(min(float(x), 50.0))


def _safe_expm1(x: float) -> float:
    """expm1() — inverse of log1p() — with overflow guard and floor at 0."""
    return max(0.0, math.expm1(min(float(x), 50.0)))


# ---------------------------------------------------------------------------
# Single building — demand
# ---------------------------------------------------------------------------

def predict_demand(
    building_id: str,
    timestamp_str: str,
    weather: dict[str, Any],
) -> dict[str, Any]:
    """
    Run ANN + XGB + Bayesian for one building.

    Returns
    -------
    dict with keys: building_id, ann_prediction, xgb_prediction,
    demand_prediction, bayes_lower, bayes_upper, uncertainty_width,
    timestamp, weather_used.
    All energy values in kWh.
    """
    models = get_models()
    building = building_registry.get(building_id)
    if building is None:
        raise ValueError(f"Unknown building_id: {building_id!r}")

    # Parse timestamp
    try:
        ts = datetime.fromisoformat(timestamp_str.replace("Z", "+00:00"))
    except ValueError:
        ts = datetime.now(timezone.utc)

    lag = get_lag_data(building_id)

    # ── Feature matrices ─────────────────────────────────────────────────
    # ANN: StandardScaler-transformed features
    X_scaled = build_demand_features_scaled(building, weather, ts, lag)
    # XGB: OrdinalEncoded only (unscaled)
    X_df     = build_demand_features(building, weather, ts, lag)

    ann_log = _predict_ann(models.ann_model, X_scaled)   # log1p(kWh)
    xgb_kwh = _predict_xgb(models.xgb_demand, X_df)       # raw kWh

    ann_kwh = _safe_expm1(ann_log)
    
    # We use only ANN for the main demand prediction as requested
    demand_kwh = ann_kwh

    # Internal fusion still used for Bayesian uncertainty meta-model inputs
    if xgb_kwh > 0.01:
        fusion_kwh = 0.55 * ann_kwh + 0.45 * xgb_kwh
    else:
        xgb_kwh = ann_kwh
        fusion_kwh = ann_kwh

    # ── Bayesian uncertainty ──────────────────────────────────────────────
    bayes_lower, bayes_upper = _predict_bayes(
        models.bayesian, ann_kwh, xgb_kwh, fusion_kwh
    )
    uncertainty_width = max(0.0, bayes_upper - bayes_lower)

    return {
        "building_id":       building_id,
        "ann_prediction":    _r2(ann_kwh),
        "xgb_prediction":    _r2(xgb_kwh),
        "demand_prediction": _r2(demand_kwh),
        "bayes_lower":       _r2(bayes_lower),
        "bayes_upper":       _r2(bayes_upper),
        "uncertainty_width": _r2(uncertainty_width),
        "timestamp":         timestamp_str,
        "weather_used":      weather,
    }


# ---------------------------------------------------------------------------
# Single building — solar
# ---------------------------------------------------------------------------

def predict_solar(
    building_id: str,
    timestamp_str: str,
    weather: dict[str, Any],
    solar_weather: dict[str, Any],
) -> dict[str, Any]:
    """
    Run XGB solar model for one building.

    Returns
    -------
    dict with keys: building_id, solar_prediction, covered_roof_area_m2,
    suitability, timestamp.
    """
    models = get_models()
    building = building_registry.get(building_id)
    if building is None:
        raise ValueError(f"Unknown building_id: {building_id!r}")

    try:
        ts = datetime.fromisoformat(timestamp_str.replace("Z", "+00:00"))
    except ValueError:
        ts = datetime.now(timezone.utc)

    lag = get_lag_data(building_id)
    X_df = build_solar_features(building, weather, solar_weather, ts, lag)

    solar_kwh = _predict_xgb_solar(models.xgb_solar, X_df)

    # Cap: a building cannot generate more than its GHI × roof area × 20 % efficiency
    ghi        = float(solar_weather.get("solar_ghi", 400.0))
    sqm        = float(building.get("sqm", 500.0))
    suitability = SUITABILITY_MAP.get(
        building.get("primaryspaceusage", ""), _DEFAULT_SUITABILITY
    )
    covered_area = sqm * suitability
    max_kwh      = (ghi / 1000.0) * covered_area * 0.20   # rough physical cap
    solar_kwh    = min(solar_kwh, max_kwh) if max_kwh > 0 else solar_kwh

    return {
        "building_id":       building_id,
        "solar_prediction":  _r2(solar_kwh),
        "covered_roof_area_m2": _r2(covered_area),
        "suitability":       suitability,
        "timestamp":         timestamp_str,
    }


# ---------------------------------------------------------------------------
# Batch — all buildings in a site (vectorised)
# ---------------------------------------------------------------------------

def predict_batch(
    site_id: str,
    timestamp_str: str,
    weather: dict[str, Any],
    solar_weather: dict[str, Any],
) -> list[dict[str, Any]]:
    """
    Run demand + solar predictions for every building in site_id.
    Uses vectorised model inference for speed.

    Returns list of combined result dicts, one per building.
    """
    models = get_models()

    site = site_registry.get(site_id)
    if site is None:
        raise ValueError(f"Unknown site_id: {site_id!r}")

    building_ids: list[str] = site["buildings"]
    buildings    = [building_registry[bid] for bid in building_ids
                    if bid in building_registry]

    if not buildings:
        return []

    try:
        ts = datetime.fromisoformat(timestamp_str.replace("Z", "+00:00"))
    except ValueError:
        ts = datetime.now(timezone.utc)

    # ── Demand batch ──────────────────────────────────────────────────────
    # Build both scaled (ANN) and unscaled (XGB) feature matrices
    X_demand_raw = build_demand_features_batch(buildings, weather, ts)

    # Scale for ANN
    from feature_builder import _scaler
    if _scaler is not None:
        X_demand_scaled = _scaler.transform(X_demand_raw.astype('float32')).astype(np.float32)
    else:
        X_demand_scaled = X_demand_raw.values.astype(np.float32)

    ann_logs = _predict_ann_batch(models.ann_model, X_demand_scaled)   # log1p(kWh), shape (N,)
    xgb_kwhs = _predict_xgb_batch(models.xgb_demand, X_demand_raw)     # raw kWh, shape (N,)

    ann_kwhs    = np.expm1(np.clip(ann_logs, 0, 50)).clip(0)
    xgb_kwhs    = np.clip(xgb_kwhs, 0, None)

    # XGB fallback for uncertainty meta-model
    xgb_invalid = xgb_kwhs < 0.01
    xgb_kwhs    = np.where(xgb_invalid, ann_kwhs, xgb_kwhs)
    
    # Original fusion logic kept strictly for Bayesian input consistency
    fusion_kwhs = np.where(xgb_invalid, ann_kwhs, 0.55 * ann_kwhs + 0.45 * xgb_kwhs)
    
    # Primary demand is ANN-only
    demand_kwhs = ann_kwhs

    # Bayesian: run per-building
    bayes_lowers, bayes_uppers = [], []
    for i, b in enumerate(buildings):
        bl, bu = _predict_bayes(
            models.bayesian,
            float(ann_kwhs[i]), float(xgb_kwhs[i]), float(fusion_kwhs[i]),
        )
        bayes_lowers.append(bl)
        bayes_uppers.append(bu)

    # ── Solar batch ───────────────────────────────────────────────────────
    X_solar    = build_solar_features_batch(buildings, weather, solar_weather, ts)
    solar_kwhs = np.array([_predict_xgb_solar(models.xgb_solar, X_solar.iloc[[i]])
                            for i in range(len(buildings))], dtype=np.float32)

    # (Physical cap already applied in _predict_xgb_solar per building, but re-apply for batch)
    for i, b in enumerate(buildings):
        ghi   = float(solar_weather.get("solar_ghi", 400.0))
        sqm_v = float(b.get("sqm", 500.0))
        suit  = SUITABILITY_MAP.get(b.get("primaryspaceusage", ""), _DEFAULT_SUITABILITY)
        max_kw = (ghi / 1000.0) * sqm_v * suit * 0.20
        if max_kw > 0:
            solar_kwhs[i] = min(float(solar_kwhs[i]), max_kw)

    # ── Assemble results ──────────────────────────────────────────────────
    results = []
    for i, b in enumerate(buildings):
        bid  = b["building_id"]
        suit = SUITABILITY_MAP.get(b.get("primaryspaceusage", ""), _DEFAULT_SUITABILITY)
        sqm_v = float(b.get("sqm", 500.0))

        results.append({
            "building_id":           bid,
            "ann_prediction":        _r2(ann_kwhs[i]),
            "xgb_prediction":        _r2(xgb_kwhs[i]),
            "demand_prediction":     _r2(demand_kwhs[i]),
            "bayes_lower":           _r2(bayes_lowers[i]),
            "bayes_upper":           _r2(bayes_uppers[i]),
            "uncertainty_width":     _r2(max(0.0, bayes_uppers[i] - bayes_lowers[i])),
            "solar_prediction":      _r2(float(solar_kwhs[i])),
            "covered_roof_area_m2":  _r2(sqm_v * suit),
            "suitability":           suit,
            "timestamp":             timestamp_str,
        })

    return results


# ---------------------------------------------------------------------------
# Low-level inference helpers
# ---------------------------------------------------------------------------

def _predict_ann(model: Any, X: np.ndarray) -> float:
    """
    Run Keras ANN on a single pre-scaled row.
    X must be a (1, 38) float32 numpy array (StandardScaler applied).
    Returns log1p(kWh) scalar.
    """
    if model is None:
        return math.log1p(90.0)   # sensible fallback ~90 kWh
    try:
        out = model.predict(X, verbose=0)
        return float(np.squeeze(out))
    except Exception as exc:
        logger.warning("ANN predict error: %s", exc)
        return math.log1p(90.0)


def _predict_ann_batch(model: Any, X: np.ndarray) -> np.ndarray:
    """
    Run Keras ANN on N pre-scaled rows.
    X must be (N, 38) float32. Returns log1p(kWh) array (N,).
    """
    N = X.shape[0] if hasattr(X, 'shape') else len(X)
    if model is None:
        return np.full(N, math.log1p(90.0), dtype=np.float32)
    try:
        out = model.predict(X, verbose=0, batch_size=256)
        return np.squeeze(out).astype(np.float32)
    except Exception as exc:
        logger.warning("ANN batch predict error: %s", exc)
        return np.full(N, math.log1p(90.0), dtype=np.float32)


def _predict_xgb(model: Any, X_df) -> float:
    """
    Run XGBoost demand on one OrdinalEncoded (unscaled) row.
    Returns raw kWh scalar.
    """
    if model is None:
        return 90.0
    try:
        return float(model.predict(X_df)[0])
    except Exception as exc:
        logger.warning("XGB demand predict error: %s", exc)
        return 90.0


def _predict_xgb_batch(model: Any, X_df) -> np.ndarray:
    """
    Run XGBoost demand on N OrdinalEncoded (unscaled) rows.
    Returns raw kWh array (N,).
    """
    N = len(X_df)
    if model is None:
        return np.full(N, 90.0, dtype=np.float32)
    try:
        return model.predict(X_df).astype(np.float32)
    except Exception as exc:
        logger.warning("XGB demand batch predict error: %s", exc)
        return np.full(N, 90.0, dtype=np.float32)


def _predict_xgb_solar(model: Any, X_df) -> float:
    """
    Run XGBoost solar on one unscaled row.
    Solar model predicts kWh directly (no log transform needed).
    Returns a non-negative kWh float.
    """
    if model is None:
        return 0.0
    try:
        raw = float(model.predict(X_df)[0])
        return max(0.0, raw)
    except Exception as exc:
        logger.warning("XGB solar predict error: %s", exc)
        return 0.0


def _predict_bayes(
    model: Any,
    ann_kwh: float,
    xgb_kwh: float,
    fusion_kwh: float,
) -> tuple[float, float]:
    """
    Run BayesianRidge meta-model to get 80 % CI bounds in kWh.
    Meta-model was trained on raw kWh predictions, so output is in kWh space.
    Returns (lower_kwh, upper_kwh).
    """
    if model is None or fusion_kwh <= 0:
        low  = max(0.0, fusion_kwh * 0.85)
        high = fusion_kwh * 1.15
        return low, high

    X_meta = build_bayesian_meta(xgb_kwh, ann_kwh)
    try:
        mean_kwh, std_arr = model.predict(X_meta, return_std=True)
        std_kwh = float(std_arr[0])

        # Cap extreme uncertainty (raw kWh std)
        std_kwh = min(std_kwh, fusion_kwh * 2.0) if fusion_kwh > 0 else std_kwh

        lower = max(0.0, float(mean_kwh[0]) - _Z80 * std_kwh)
        upper = max(lower + 0.01, float(mean_kwh[0]) + _Z80 * std_kwh)

        return lower, upper

    except Exception as exc:
        logger.debug("Bayesian fallback: %s", exc)
        return max(0.0, fusion_kwh * 0.85), fusion_kwh * 1.15
