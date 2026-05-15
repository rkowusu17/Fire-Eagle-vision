"""
Rapid Response — Model Singleton / Dependency Injection

Uses FastAPI's lifespan to load all models ONCE at startup
and share them across all requests via app.state.
This is the production-safe pattern: never load a model per-request.
"""
import os
import sys
import json
import logging
import joblib
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request

logger = logging.getLogger("rapid_response.dependencies")

# ── Resolve project root so imports work regardless of CWD ──────────────────
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

MODELS_DIR = os.path.join(PROJECT_ROOT, "outputs", "models")
DATA_DIR   = os.path.join(PROJECT_ROOT, "data", "processed")


def load_all_models() -> dict:
    """
    Loads every artifact needed for inference.
    Called once at startup — NOT per request.
    Returns a dict that is stored in app.state.
    """
    logger.info("═══ Rapid Response — Loading model artifacts ═══")

    # ── Fold A: IoT / XGBoost ───────────────────────────────────────────────
    iot_model_path = os.path.join(MODELS_DIR, "PRODUCTION_iot_fire_model.pkl")
    iot_meta_path  = os.path.join(MODELS_DIR, "iot_model_metadata.json")

    logger.info(f"Loading Fold A (IoT) model from {iot_model_path}")
    iot_model = joblib.load(iot_model_path)

    with open(iot_meta_path, "r") as f:
        iot_metadata = json.load(f)

    iot_features  = iot_metadata.get("features", [
        "UTC", "Temperature[C]", "Humidity[%]", "TVOC[ppb]", "eCO2[ppm]",
        "Raw H2", "Raw Ethanol", "Pressure[hPa]", "PM1.0", "PM2.5",
        "NC0.5", "NC1.0", "NC2.5", "CNT"
    ])
    iot_threshold = iot_metadata.get("threshold", 0.3732)
    logger.info(f"  ✓ Fold A loaded — model: {iot_metadata.get('model_name')} | threshold: {iot_threshold:.4f}")

    # ── Fold B: Historical / RandomForest ───────────────────────────────────
    from src.fold_b.features.inference_pipeline import FoldBPreprocessor

    hist_model_path = os.path.join(MODELS_DIR, "PRODUCTION_response_model.pkl")
    hist_meta_path  = os.path.join(MODELS_DIR, "model_metadata.json")

    logger.info(f"Loading Fold B (Historical) model from {hist_model_path}")
    hist_preprocessor = FoldBPreprocessor(MODELS_DIR)
    hist_model        = joblib.load(hist_model_path)

    with open(hist_meta_path, "r") as f:
        hist_metadata = json.load(f)

    logger.info(f"  ✓ Fold B loaded — model: {hist_metadata.get('model_name')} | R²: {hist_metadata.get('test_r2', 'N/A')}")

    logger.info("═══ All models loaded successfully ═══")

    return {
        # Fold A
        "iot_model":      iot_model,
        "iot_features":   iot_features,
        "iot_threshold":  iot_threshold,
        "iot_model_name": iot_metadata.get("model_name", "XGBoost"),
        # Fold B
        "hist_preprocessor": hist_preprocessor,
        "hist_model":        hist_model,
        "hist_model_name":   hist_metadata.get("model_name", "RandomForest_Regressor"),
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI lifespan context manager.
    Everything before 'yield' runs at startup; everything after at shutdown.
    """
    logger.info("Starting Rapid Response API…")
    try:
        app.state.models = load_all_models()
        app.state.models_loaded = True
    except Exception as e:
        logger.critical(f"FATAL: Model loading failed — {e}", exc_info=True)
        app.state.models = {}
        app.state.models_loaded = False

    yield  # ← API is live here

    logger.info("Rapid Response API shutting down. Releasing resources.")
    app.state.models = {}


# ── Dependency helpers (injected into route handlers) ───────────────────────

def get_models(request: Request) -> dict:
    """Dependency that provides the pre-loaded model registry."""
    if not getattr(request.app.state, "models_loaded", False):
        from fastapi import HTTPException
        raise HTTPException(status_code=503, detail="Models not loaded. Service unavailable.")
    return request.app.state.models
