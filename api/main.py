"""
Rapid Response — FastAPI Application Entry Point

Run locally:
    uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

Run in production (Gunicorn + Uvicorn workers):
    gunicorn api.main:app -k uvicorn.workers.UvicornWorker -w 2 -b 0.0.0.0:8000
"""
import logging
import time
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.dependencies import lifespan
from api.routers.predict import router as predict_router
from api.routers.health  import router as health_router

# ── Logging ─────────────────────────────────────────────────────────────────
logging.basicConfig(
    level  = logging.INFO,
    format = "%(asctime)s | %(levelname)-8s | %(name)s — %(message)s",
    datefmt= "%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("rapid_response.main")

# ── App Definition ───────────────────────────────────────────────────────────
app = FastAPI(
    title       = "Rapid Response — Fire Risk Prediction API",
    description = (
        "## 🦅 Rapid Response\n\n"
        "A dual-model fire risk intelligence API for Zaptek's Rapid Response System.\n\n"
        "### Models\n"
        "- **Fold A (IoT):** XGBoost classifier on real-time MQ-2/DHT11/PMS5003 sensor data\n"
        "- **Fold B (Historical):** Random Forest Regressor on Civil Defense incident history (R²=0.74)\n"
        "- **Convergence:** Weighted fusion — 35% IoT + 65% Historical → single risk probability\n\n"
        "### Primary Endpoint\n"
        "`POST /api/v1/predict/convergence` — full dual-model fused prediction\n\n"
        "### Alert Logic\n"
        "Alert triggered when `fused_risk_probability ≥ 0.5` (High) OR `iot_prob ≥ calibrated_threshold`"
    ),
    version     = "1.0.0",
    contact     = {"name": "Zaptek Engineering", "email": "samuelagyemang@zaptekghana.com", "url": "https://www.zaptekghana.com"},
    license_info= {"name": "Zaptek Engineering"},
    lifespan    = lifespan,
)

# ── CORS (adjust origins for production) ────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins     = ["*"],   # Tighten to specific domains in prod
    allow_credentials = True,
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)

# ── Request Latency Logging Middleware ───────────────────────────────────────
@app.middleware("http")
async def log_requests(request: Request, call_next):
    start   = time.perf_counter()
    response = await call_next(request)
    elapsed = (time.perf_counter() - start) * 1000
    logger.info(f"{request.method} {request.url.path} → {response.status_code} [{elapsed:.1f}ms]")
    return response

# ── Global Exception Handler ─────────────────────────────────────────────────
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.exception(f"Unhandled exception on {request.url.path}")
    return JSONResponse(
        status_code = 500,
        content     = {"detail": "Internal server error. Check API logs."},
    )

# ── Include Routers ──────────────────────────────────────────────────────────
app.include_router(health_router)
app.include_router(predict_router)

logger.info("Rapid Response FastAPI app configured.")
