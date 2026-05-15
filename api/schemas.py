"""
Rapid Response — Pydantic Schemas
Input validation for all API endpoints.
Designed to accept fire incident data from any location globally.
"""
from pydantic import BaseModel, Field
from typing import Optional
from enum import Enum


# ─────────────────────────────────────────────
# Enums
# ─────────────────────────────────────────────

class ResponseCode(str, Enum):
    ST = "ST"; A = "A"; B = "B"; C = "C"
    D = "D"; E = "E"; AL = "AL"; NF = "NF"
    SR = "SR"; DG = "DG"; TT = "TT"; OT = "OT"
    DR = "DR"; IV = "IV"; BO = "BO"; ME = "ME"

class EventTypeGroup(str, Enum):
    Fire       = "Fire"
    Medical    = "Medical"
    FR         = "FR"
    OF         = "OF"
    VF         = "VF"
    Other      = "Other"

class RiskStatus(str, Enum):
    Low    = "Low"
    Medium = "Medium"
    High   = "High"


# ─────────────────────────────────────────────
# Request Schemas
# ─────────────────────────────────────────────

class IoTTelemetry(BaseModel):
    """
    Real-time sensor readings from edge hardware (MQ-2, DHT11, PMS5003).
    Matches the Fold A / XGBoost feature set.
    Accepts readings from sensors deployed in any climate or location globally.
    """
    UTC:            float = Field(..., description="Unix timestamp of the reading")
    Temperature_C:  float = Field(..., alias="Temperature[C]",  ge=-90,  le=60,    description="Ambient temperature in °C (global range)")
    Humidity_pct:   float = Field(..., alias="Humidity[%]",     ge=0,    le=100,   description="Relative humidity %")
    TVOC_ppb:       float = Field(..., alias="TVOC[ppb]",       ge=0,              description="Total VOC (ppb)")
    eCO2_ppm:       float = Field(..., alias="eCO2[ppm]",       ge=0,              description="Estimated CO₂ (ppm)")
    Raw_H2:         float = Field(..., alias="Raw H2",          ge=0,              description="Raw H₂ sensor value")
    Raw_Ethanol:    float = Field(..., alias="Raw Ethanol",     ge=0,              description="Raw ethanol sensor value")
    Pressure_hPa:   float = Field(..., alias="Pressure[hPa]",  ge=300,  le=1100,  description="Barometric pressure hPa (covers high-altitude deployments)")
    PM1_0:          float = Field(..., alias="PM1.0",           ge=0,              description="PM1.0 particulate μg/m³")
    PM2_5:          float = Field(..., alias="PM2.5",           ge=0,              description="PM2.5 particulate μg/m³")
    NC0_5:          float = Field(0.0, alias="NC0.5",           ge=0,              description="Particle count >0.5μm")
    NC1_0:          float = Field(0.0, alias="NC1.0",           ge=0,              description="Particle count >1.0μm")
    NC2_5:          float = Field(0.0, alias="NC2.5",           ge=0,              description="Particle count >2.5μm")
    CNT:            float = Field(0.0,                          ge=0,              description="Sample count")

    model_config = {"populate_by_name": True}


class IncidentContext(BaseModel):
    """
    Historical / contextual data for Fold B Civil Defense risk scoring.
    Accepts incident locations from anywhere in the world.
    Neighbourhood stats are looked up by name; unknown neighbourhoods
    will receive neutral fallback values (0) for historical features.
    """
    neighbourhood_name: str   = Field(...,        description="Name of the area / neighbourhood where the incident occurred")
    latitude:           float = Field(...,  ge=-90.0,  le=90.0,   description="Incident latitude  (global range: -90 to 90)")
    longitude:          float = Field(...,  ge=-180.0, le=180.0,  description="Incident longitude (global range: -180 to 180)")
    dispatch_datetime:  str   = Field(...,        description="Dispatch datetime, e.g. '2026-07-15 14:00:00'")
    response_code:      str   = Field("OT",       description="Civil Defense / emergency response code (e.g. A, B, OT, ST)")
    event_type_group:   str   = Field("Other",    description="Incident type (e.g. Fire, Medical, FR, OF, VF, Other)")


class ConvergencePredictRequest(BaseModel):
    """Full dual-model convergence request body."""
    iot_telemetry:    IoTTelemetry    = Field(..., description="Real-time IoT sensor readings")
    incident_context: IncidentContext = Field(..., description="Historical incident context")


class IoTPredictRequest(BaseModel):
    """Standalone IoT-only prediction request."""
    iot_telemetry: IoTTelemetry


class HistoricalPredictRequest(BaseModel):
    """Standalone historical risk request."""
    incident_context: IncidentContext


# ─────────────────────────────────────────────
# Response Schemas
# ─────────────────────────────────────────────

class IoTPredictResponse(BaseModel):
    iot_fire_probability: float = Field(..., description="Probability of fire from IoT sensors (0–1)")
    fire_detected:        bool  = Field(..., description="Whether threshold was exceeded")
    threshold_used:       float = Field(..., description="Decision threshold applied")
    model:                str   = Field(..., description="Model name used")

class HistoricalPredictResponse(BaseModel):
    historical_risk_score: float  = Field(..., description="Predicted civil defense risk score (0–10)")
    risk_status:           RiskStatus

class LocationScope(BaseModel):
    """Metadata about whether the prediction used local historical data or sensor-only fallback."""
    neighbourhood_known:      bool  = Field(..., description="True if the neighbourhood matched a known Edmonton record")
    historical_data_used:     bool  = Field(..., description="True if historical features contributed meaningfully")
    sensor_weight_applied:    float = Field(..., description="IoT sensor weight actually used in fusion (0–1)")
    historical_weight_applied:float = Field(..., description="Historical weight actually used in fusion (0–1)")
    model_trained_region:     str   = Field("Edmonton, Canada", description="Geographic region the historical model was trained on")
    fallback_reason:          Optional[str] = Field(None, description="Reason sensor-only weights were applied, if applicable")

class ConvergencePredictResponse(BaseModel):
    iot_probability:        float         = Field(..., description="Raw IoT fire probability (0–1)")
    historical_risk_score:  float         = Field(..., description="Historical risk score (0–10)")
    fused_risk_probability: float         = Field(..., description="Weighted fusion result (0–1)")
    risk_status:            RiskStatus    = Field(..., description="Discrete alert level: Low / Medium / High")
    alert_triggered:        bool          = Field(..., description="Whether emergency alert threshold was met")
    data_scope:             LocationScope = Field(..., description="Transparency metadata about data coverage and weights used")

class HealthResponse(BaseModel):
    status:       str
    models_loaded: bool
    fold_a_model: str
    fold_b_model: str
    version:      str
