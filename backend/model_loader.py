"""
model_loader.py — Load all four ML model files at application startup.

Model files
-----------
  ann_bdg2_only.keras       → ann_model   (keras 3.x Sequential)
  xgb_energy_model.pkl      → xgb_demand  (XGBRegressor)
  xgb_solar_model (1).pkl   → xgb_solar   (XGBRegressor)
  bayesian_meta_model.pkl   → bayesian    (sklearn BayesianRidge)

ANN loading strategy
--------------------
The .keras file was saved with keras 3.x, so:
  A) keras.models.load_model()  — native keras 3.x loader  (primary)
  B) h5py weight extraction into a tf.keras 2.x rebuilt model (fallback)
  C) tf.keras.models.load_model() — direct tf.keras 2.x attempt (last resort)

numpy._core shim
----------------
Bayesian pickle was created with numpy 2.x which uses numpy._core.*
sub-modules. numpy 1.x only has numpy.core.*. We inject aliases so
pickle.load() can resolve the references.
"""

from __future__ import annotations

import logging
import os
import pathlib
import sys
from dataclasses import dataclass, field
from typing import Any

# ── Set KERAS_BACKEND before any keras import ─────────────────────────────────
os.environ.setdefault("KERAS_BACKEND", "tensorflow")
# Suppress verbose TF C++ log (set before 'import tensorflow')
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

logger = logging.getLogger(__name__)

BASE_DIR  = pathlib.Path(__file__).parent.parent
MODEL_DIR = BASE_DIR / "models"


# ── numpy._core compatibility shim ────────────────────────────────────────────
def _patch_numpy_core() -> None:
    """
    Register numpy._core.* aliases for numpy 1.x so that sklearn pickles
    created with numpy 2.x can be loaded without error.
    """
    try:
        import numpy.core as _np_core
        if "numpy._core" not in sys.modules:
            sys.modules["numpy._core"] = _np_core
            _subs = [
                "multiarray", "numerictypes", "umath", "fromnumeric",
                "numeric", "function_base", "defchararray", "records",
                "_exceptions", "overrides", "_ufunc_config",
                "_type_aliases", "_dtype_ctypes", "_internal",
                "_multiarray_umath",
            ]
            for sub in _subs:
                key = f"numpy._core.{sub}"
                orig = f"numpy.core.{sub}"
                if orig in sys.modules:
                    sys.modules.setdefault(key, sys.modules[orig])
                elif hasattr(_np_core, sub):
                    sys.modules.setdefault(key, getattr(_np_core, sub))
    except Exception as exc:
        logger.debug("numpy._core shim skipped: %s", exc)


# Apply shim at module load time (before any pickle.load)
_patch_numpy_core()


# ── Model bundle ──────────────────────────────────────────────────────────────
@dataclass
class ModelBundle:
    ann_model:     Any  = None   # keras.Model
    xgb_demand:    Any  = None   # xgboost.XGBRegressor
    xgb_solar:     Any  = None   # xgboost.XGBRegressor
    bayesian:      Any  = None   # sklearn BayesianRidge
    models_loaded: bool = False
    load_errors:   list[str] = field(default_factory=list)


_bundle = ModelBundle()


# ── PKL loader ────────────────────────────────────────────────────────────────
def _try_load_pkl(candidates: list[str]) -> Any:
    """Try each filename; return first successfully unpickled object."""
    import pickle

    _patch_numpy_core()  # ensure shim is active

    for name in candidates:
        p = MODEL_DIR / name
        if not p.exists():
            continue
        logger.info("Loading PKL model: %s", p.name)
        try:
            with open(p, "rb") as fh:
                obj = pickle.load(fh)
            logger.info("  ✓ %s  (type=%s)", p.name, type(obj).__name__)
            return obj
        except Exception as exc:
            logger.warning("  ✗ Failed %s: %s", p.name, exc)

    logger.warning("None of candidates found: %s", candidates)
    return None


# ── Keras loader ──────────────────────────────────────────────────────────────
def _try_load_keras(candidates: list[str]) -> Any:
    """
    Try each filename; return first successfully loaded Keras model.

    Strategy A  keras 3.x native   — keras.models.load_model()
    Strategy B  weight extraction  — parse config.json + copy h5 weights
    Strategy C  tf.keras direct    — tf.keras.models.load_model()
    """
    import json, tempfile, zipfile, shutil

    for name in candidates:
        p = MODEL_DIR / name
        if not p.exists():
            continue

        logger.info("Loading Keras model: %s", p.name)

        # ── A: keras 3.x native ───────────────────────────────────────────
        try:
            import keras  # type: ignore
            mdl = keras.models.load_model(str(p), compile=False)
            logger.info("  ✓ %s (keras3)  in=%s  out=%s",
                        p.name, mdl.input_shape, mdl.output_shape)
            return mdl
        except Exception as exc_a:
            logger.debug("  [A] keras3 failed: %s", exc_a)

        # ── B: h5py weight extraction ─────────────────────────────────────
        is_zip = (p.suffix == ".keras" or zipfile.is_zipfile(str(p)))
        if is_zip:
            tmp = None
            try:
                import tensorflow as tf  # type: ignore
                import h5py              # type: ignore
                tmp = tempfile.mkdtemp(prefix="ev3d_k_")

                with zipfile.ZipFile(str(p)) as zf:
                    zf.extractall(tmp)

                cfg_path = pathlib.Path(tmp) / "config.json"
                wt_path  = pathlib.Path(tmp) / "model.weights.h5"

                if not cfg_path.exists():
                    raise FileNotFoundError("config.json not found in archive")
                if not wt_path.exists():
                    raise FileNotFoundError("model.weights.h5 not found in archive")

                # Parse architecture
                cfg = json.loads(cfg_path.read_text())
                outer = cfg.get("config", cfg)
                if isinstance(outer, dict) and "config" in outer:
                    outer = outer["config"]
                layer_cfgs = outer.get("layers", [])

                inp_shape = None
                tf_layers: list[Any] = []

                for lyr in layer_cfgs:
                    cn = lyr.get("class_name", "")
                    lc = lyr.get("config", {})

                    if cn == "InputLayer":
                        bs = (lc.get("batch_input_shape")
                              or lc.get("batch_shape")
                              or [None, 38])
                        inp_shape = tuple(bs[1:])

                    elif cn == "Dense":
                        act = lc.get("activation", "linear")
                        if isinstance(act, dict):
                            act = (act.get("config", {}).get("activation")
                                   or act.get("class_name", "linear").lower())
                        tf_layers.append(tf.keras.layers.Dense(
                            lc["units"], activation=act,
                            name=lc.get("name")))

                    elif cn == "BatchNormalization":
                        tf_layers.append(tf.keras.layers.BatchNormalization(
                            axis=lc.get("axis", -1),
                            momentum=lc.get("momentum", 0.99),
                            epsilon=lc.get("epsilon", 0.001),
                            name=lc.get("name")))

                    elif cn == "Dropout":
                        tf_layers.append(tf.keras.layers.Dropout(
                            lc.get("rate", 0.0),
                            name=lc.get("name")))

                if not inp_shape or not tf_layers:
                    raise ValueError(
                        f"Could not reconstruct architecture "
                        f"(inp_shape={inp_shape}, layers={len(tf_layers)})")

                # Build model (this allocates all variables)
                model = tf.keras.Sequential(
                    [tf.keras.Input(shape=inp_shape)] + tf_layers)

                # Collect all saved arrays from h5 in alphabetical order
                def _collect(grp: Any, buf: list) -> list:
                    for k in sorted(grp.keys()):
                        v = grp[k]
                        if isinstance(v, h5py.Dataset):
                            buf.append(v[()])
                        else:
                            _collect(v, buf)
                    return buf

                with h5py.File(str(wt_path), "r") as hf:
                    saved = _collect(hf, [])

                trainable  = [v for l in model.layers for v in l.trainable_weights]
                nontrainable = [v for l in model.layers for v in l.non_trainable_weights]
                all_vars   = trainable + nontrainable

                if len(saved) != len(all_vars):
                    raise ValueError(
                        f"Weight count mismatch: model={len(all_vars)}, "
                        f"h5={len(saved)}")

                for var, arr in zip(all_vars, saved):
                    var.assign(arr)

                logger.info("  ✓ %s (weight-extract)  in=%s  out=%s",
                            p.name, model.input_shape, model.output_shape)
                return model

            except Exception as exc_b:
                logger.warning("  [B] weight-extract failed for %s: %s",
                               p.name, exc_b)
            finally:
                if tmp:
                    shutil.rmtree(tmp, ignore_errors=True)

        # ── C: tf.keras direct ────────────────────────────────────────────
        try:
            import tensorflow as tf  # type: ignore
            mdl = tf.keras.models.load_model(str(p), compile=False)
            logger.info("  ✓ %s (tf.keras)  in=%s", p.name, mdl.input_shape)
            return mdl
        except Exception as exc_c:
            logger.warning("  [C] tf.keras failed for %s: %s", p.name, exc_c)

    logger.warning("No Keras model found from candidates: %s", candidates)
    return None


# ── Public loader ─────────────────────────────────────────────────────────────
def load_all_models() -> ModelBundle:
    """Load all four model files and populate the global ModelBundle."""
    global _bundle

    logger.info("=" * 60)
    logger.info("Loading ML models from %s", MODEL_DIR)
    logger.info("=" * 60)

    # ANN
    _bundle.ann_model = _try_load_keras([
        "ann_bdg2_only.keras",
        "ann_model.keras",
        "ann_model.h5",
        "ann_bdg2_only.h5",
    ])
    if _bundle.ann_model is None:
        _bundle.load_errors.append("ANN model not loaded")

    # XGBoost demand
    _bundle.xgb_demand = _try_load_pkl([
        "xgb_energy_model.pkl",
        "xgb_demand.pkl",
        "xgb_demand_model.pkl",
    ])
    if _bundle.xgb_demand is None:
        _bundle.load_errors.append("XGBoost demand model not loaded")

    # XGBoost solar
    _bundle.xgb_solar = _try_load_pkl([
        "xgb_solar_model (1).pkl",
        "xgb_solar_model.pkl",
        "xgb_solar.pkl",
    ])
    if _bundle.xgb_solar is None:
        _bundle.load_errors.append("XGBoost solar model not loaded")

    # Bayesian
    _bundle.bayesian = _try_load_pkl([
        "bayesian_meta_model.pkl",
        "bayesian_uncertainty.pkl",
        "bayesian_model.pkl",
    ])
    if _bundle.bayesian is None:
        _bundle.load_errors.append("Bayesian model not loaded")

    # Summary
    _bundle.models_loaded = all([
        _bundle.ann_model  is not None,
        _bundle.xgb_demand is not None,
        _bundle.xgb_solar  is not None,
        _bundle.bayesian   is not None,
    ])

    if _bundle.models_loaded:
        logger.info("✅ All 4 models loaded successfully.")
    else:
        xgb_ok = (_bundle.xgb_demand is not None
                  and _bundle.xgb_solar is not None)
        logger.warning("⚠️  Some models failed: %s", _bundle.load_errors)
        if xgb_ok:
            logger.info(
                "ℹ️  XGBoost models ready — "
                "demand+solar predictions will run with graceful fallbacks.")

    return _bundle


def get_models() -> ModelBundle:
    """Return the already-loaded ModelBundle (populated at startup)."""
    return _bundle
