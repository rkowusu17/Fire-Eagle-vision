"""
Rapid Response — FastAPI Routers

Three prediction surfaces:
  POST /api/v1/predict/iot           → Fold A only  (IoT sensor alarm)
  POST /api/v1/predict/historical    → Fold B only  (Civil Defense risk score)
  POST /api/v1/predict/convergence   → Fused output (primary production endpoint)
"""
import logging
import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException

from api.schemas import (
    IoTPredictRequest,    IoTPredictResponse,
    HistoricalPredictRequest, HistoricalPredictResponse,
    ConvergencePredictRequest, ConvergencePredictResponse,
    LocationScope, RiskStatus,
)
from api.dependencies import get_models

import sys, os
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.convergence.risk_fusion import fuse_risk, get_risk_status

logger = logging.getLogger("rapid_response.routers.predict")

router = APIRouter(prefix="/api/v1/predict", tags=["Predictions"])


# ────────────────────────────────────────────────────────────────────────────
# Helpers
# ────────────────────────────────────────────────────────────────────────────

def _build_iot_df(telemetry, features: list) -> pd.DataFrame:
    """
    Converts the validated Pydantic IoTTelemetry schema into a
    DataFrame whose columns match the exact Fold A feature list.
    Uses model_dump(by_alias=True) to recover the original column names
    (e.g. 'Temperature[C]') expected by the XGBoost model.
    """
    raw = telemetry.model_dump(by_alias=True)
    df  = pd.DataFrame([raw])
    # Ensure all expected features exist; fill with 0 if absent
    for feat in features:
        if feat not in df.columns:
            df[feat] = 0.0
    return df[features]


def _build_hist_df(context) -> pd.DataFrame:
    """Converts the IncidentContext schema to a raw DataFrame for Fold B."""
    raw = context.model_dump()
    # response_code is a plain string — pass it through directly
    return pd.DataFrame([raw])


# ────────────────────────────────────────────────────────────────────────────
# Route 1 — Fold A: IoT Sensor Alarm
# ────────────────────────────────────────────────────────────────────────────

@router.post(
    "/iot",
    response_model=IoTPredictResponse,
    summary="IoT Fire Alarm (Fold A)",
    description=(
        "Runs real-time MQ-2/DHT11/PMS5003 sensor readings through the "
        "XGBoost Fold A classifier. Returns a fire probability and a "
        "binary alarm flag based on the calibrated threshold."
    ),
)
async def predict_iot(
    body:   IoTPredictRequest,
    models: dict = Depends(get_models),
) -> IoTPredictResponse:
    try:
        iot_model     = models["iot_model"]
        iot_features  = models["iot_features"]
        iot_threshold = models["iot_threshold"]
        model_name    = models["iot_model_name"]

        df      = _build_iot_df(body.iot_telemetry, iot_features)
        prob    = float(iot_model.predict_proba(df)[0, 1])
        alarmed = prob >= iot_threshold

        if alarmed:
            logger.warning(f"[FOLD A ALARM] prob={prob:.4f} ≥ threshold={iot_threshold:.4f}")

        return IoTPredictResponse(
            iot_fire_probability = round(prob, 4),
            fire_detected        = alarmed,
            threshold_used       = round(iot_threshold, 4),
            model                = model_name,
        )
    except Exception as e:
        logger.exception("Fold A inference error")
        raise HTTPException(status_code=500, detail=f"Fold A inference failed: {str(e)}")


# ────────────────────────────────────────────────────────────────────────────
# Route 2 — Fold B: Historical Civil Defense Risk
# ────────────────────────────────────────────────────────────────────────────

@router.post(
    "/historical",
    response_model=HistoricalPredictResponse,
    summary="Historical Risk Score (Fold B)",
    description=(
        "Scores an incident context against the Civil Defense historical model "
        "(Random Forest Regressor, R²=0.74). Returns a risk score on a 0–10 scale "
        "and a discrete Low / Medium / High status."
    ),
)
async def predict_historical(
    body:   HistoricalPredictRequest,
    models: dict = Depends(get_models),
) -> HistoricalPredictResponse:
    try:
        preprocessor = models["hist_preprocessor"]
        hist_model   = models["hist_model"]

        raw_df    = _build_hist_df(body.incident_context)
        processed = preprocessor.preprocess(raw_df)
        score     = float(hist_model.predict(processed)[0])
        score     = float(np.clip(score, 0, 10))

        status = get_risk_status(score / 10.0)

        return HistoricalPredictResponse(
            historical_risk_score = round(score, 2),
            risk_status           = RiskStatus(status),
        )
    except Exception as e:
        logger.exception("Fold B inference error")
        raise HTTPException(status_code=500, detail=f"Fold B inference failed: {str(e)}")


# Edmonton city centre reference coordinates (used to measure "known region" proximity)
_EDMONTON_LAT  =  53.5461
_EDMONTON_LON  = -113.4938
# Threshold: locations within ~300 km of Edmonton are considered "within region"
_EDMONTON_RADIUS_KM = 300.0

# Standard weights (Edmonton / known region)
_W_SENSOR_DEFAULT  = 0.35
_W_HISTORY_DEFAULT = 0.65

# Fallback weights (global / unknown location)
_W_SENSOR_FALLBACK  = 0.80
_W_HISTORY_FALLBACK = 0.20


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Returns great-circle distance in kilometres between two lat/lon points."""
    import math
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _check_location_scope(
    preprocessor,
    neighbourhood_name: str,
    lat: float,
    lon: float,
) -> tuple[bool, bool, str | None]:
    """
    Determines whether a location has Edmonton historical coverage.

    Returns:
        neighbourhood_known  — True if the name matched a row in the neighbourhood stats CSV
        within_region        — True if coordinates are within _EDMONTON_RADIUS_KM of Edmonton
        fallback_reason      — Human-readable explanation when fallback weights are applied
    """
    # 1. Check neighbourhood name lookup
    neighbourhood_known = False
    if preprocessor.nbhd_stats is not None:
        known_names = preprocessor.nbhd_stats["neighbourhood_name"].str.lower().tolist()
        neighbourhood_known = neighbourhood_name.lower() in known_names

    # 2. Check coordinate proximity to Edmonton
    dist_km = _haversine_km(lat, lon, _EDMONTON_LAT, _EDMONTON_LON)
    within_region = dist_km <= _EDMONTON_RADIUS_KM

    # 3. Determine fallback reason
    fallback_reason = None
    if not neighbourhood_known and not within_region:
        fallback_reason = (
            f"Location is {dist_km:.0f} km from Edmonton (trained region). "
            "Neighbourhood not found in historical records. "
            f"Sensor-only weights applied ({int(_W_SENSOR_FALLBACK*100)}% IoT / {int(_W_HISTORY_FALLBACK*100)}% Historical)."
        )
    elif not neighbourhood_known:
        fallback_reason = (
            f"Neighbourhood '{neighbourhood_name}' not found in Edmonton historical records. "
            f"Reduced historical weight applied ({int(_W_SENSOR_FALLBACK*100)}% IoT / {int(_W_HISTORY_FALLBACK*100)}% Historical)."
        )

    return neighbourhood_known, within_region, fallback_reason


# ────────────────────────────────────────────────────────────────────────────
# Route 3 — Convergence: Full Dual-Model Fusion  ← PRIMARY ENDPOINT
# ────────────────────────────────────────────────────────────────────────────

@router.post(
    "/convergence",
    response_model=ConvergencePredictResponse,
    summary="Fused Fire Risk — Convergence Engine (Primary)",
    description=(
        "**Primary production endpoint.**\n\n"
        "Runs both Fold A (IoT sensors) and Fold B (Historical Civil Defense) and "
        "returns a single fused risk probability with an actionable alert level.\n\n"
        "**Dynamic Weight Adjustment:** If the incident location is outside the Edmonton "
        "training region OR the neighbourhood name is unknown, fusion weights automatically "
        "shift to **80% IoT / 20% Historical** to avoid misleading historical extrapolation. "
        "The `data_scope` field in every response documents exactly which weights were used "
        "and why.\n\n"
        "An alert is triggered when `risk_status = High` OR `iot_prob ≥ calibrated_threshold`."
    ),
)
async def predict_convergence(
    body:   ConvergencePredictRequest,
    models: dict = Depends(get_models),
) -> ConvergencePredictResponse:
    try:
        # ── Fold A: IoT sensor probability ───────────────────────────────────
        iot_model     = models["iot_model"]
        iot_features  = models["iot_features"]
        iot_threshold = models["iot_threshold"]

        iot_df   = _build_iot_df(body.iot_telemetry, iot_features)
        iot_prob = float(iot_model.predict_proba(iot_df)[0, 1])

        # ── Fold B: Historical civil defense risk score ───────────────────────
        preprocessor = models["hist_preprocessor"]
        hist_model   = models["hist_model"]

        hist_df        = _build_hist_df(body.incident_context)
        hist_processed = preprocessor.preprocess(hist_df)
        hist_score     = float(np.clip(hist_model.predict(hist_processed)[0], 0, 10))

        # ── Location scope check: determine fusion weights dynamically ────────
        ctx = body.incident_context
        neighbourhood_known, within_region, fallback_reason = _check_location_scope(
            preprocessor,
            neighbourhood_name = ctx.neighbourhood_name,
            lat                = ctx.latitude,
            lon                = ctx.longitude,
        )

        # Apply standard weights only when we have confident historical coverage
        historical_data_used = neighbourhood_known or within_region
        if historical_data_used:
            w_sensor  = _W_SENSOR_DEFAULT    # 0.35
            w_history = _W_HISTORY_DEFAULT   # 0.65
        else:
            w_sensor  = _W_SENSOR_FALLBACK   # 0.80
            w_history = _W_HISTORY_FALLBACK  # 0.20

        # ── Convergence fusion with chosen weights ────────────────────────────
        fused_prob = fuse_risk(iot_prob, hist_score, w_sensor=w_sensor, w_history=w_history)
        status     = get_risk_status(fused_prob)
        alert      = (status == "High") or (iot_prob >= iot_threshold)

        logger.info(
            f"[CONVERGENCE] neighbourhood_known={neighbourhood_known} | within_region={within_region} "
            f"| w_sensor={w_sensor} | w_history={w_history} | iot={iot_prob:.4f} "
            f"| hist={hist_score:.2f} | fused={fused_prob:.4f} | status={status} | alert={alert}"
        )

        scope = LocationScope(
            neighbourhood_known       = neighbourhood_known,
            historical_data_used      = historical_data_used,
            sensor_weight_applied     = w_sensor,
            historical_weight_applied = w_history,
            model_trained_region      = "Edmonton, Canada",
            fallback_reason           = fallback_reason,
        )

        return ConvergencePredictResponse(
            iot_probability        = round(iot_prob, 4),
            historical_risk_score  = round(hist_score, 2),
            fused_risk_probability = round(fused_prob, 4),
            risk_status            = RiskStatus(status),
            alert_triggered        = alert,
            data_scope             = scope,
        )
    except Exception as e:
        logger.exception("Convergence inference error")
        raise HTTPException(status_code=500, detail=f"Convergence inference failed: {str(e)}")



