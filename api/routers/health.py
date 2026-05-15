"""
Rapid Response — Health & Model Info Endpoints
"""
import platform
import logging
from fastapi import APIRouter, Request
from api.schemas import HealthResponse

logger = logging.getLogger("rapid_response.routers.health")
router = APIRouter(tags=["Health"])

API_VERSION = "1.0.0"


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health Check",
    description="Lightweight liveness probe. Returns 200 if models are loaded and the service is ready.",
)
async def health_check(request: Request) -> HealthResponse:
    models_loaded = getattr(request.app.state, "models_loaded", False)
    models        = getattr(request.app.state, "models", {})

    return HealthResponse(
        status        = "ok" if models_loaded else "degraded",
        models_loaded = models_loaded,
        fold_a_model  = models.get("iot_model_name",  "not loaded"),
        fold_b_model  = models.get("hist_model_name", "not loaded"),
        version       = API_VERSION,
    )


@router.get(
    "/",
    include_in_schema=False,
)
async def root():
    return {
        "service":  "Rapid Response Fire Risk Prediction API",
        "version":  API_VERSION,
        "docs":     "/docs",
        "redoc":    "/redoc",
        "health":   "/health",
    }
