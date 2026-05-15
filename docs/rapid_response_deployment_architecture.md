# 🦅 Rapid Response — FastAPI Deployment Architecture

> **Model:** Random Forest Regressor (Fold B, R²=0.74) + XGBoost Classifier (Fold A, F1≈1.0)  
> **Stack:** FastAPI · Uvicorn · Gunicorn · Docker · Render (free tier) or Railway

---

## 1. Why These Technology Choices

### FastAPI — not Flask, not Django

| Concern         | FastAPI Advantage                                                      |
| --------------- | ---------------------------------------------------------------------- |
| **Performance** | Async ASGI — handles concurrent IoT sensor bursts without blocking     |
| **Auto-docs**   | Swagger UI + ReDoc generated from Pydantic schemas — free API docs     |
| **Type safety** | Pydantic v2 validates every field _before_ it reaches the model        |
| **Standards**   | OpenAPI 3.1 compliant — easy to integrate with any client or dashboard |

### Gunicorn + Uvicorn workers — not a single Uvicorn process

A single Uvicorn process is single-threaded. The Random Forest `predict()` call is **CPU-bound** (it traverses 100 trees synchronously). Gunicorn forks **2 worker processes**, letting the OS schedule them on separate cores — doubling throughput at zero code cost.

```
Request → Nginx → Gunicorn (process manager)
                       ├── Uvicorn Worker 1  ← handles request A
                       └── Uvicorn Worker 2  ← handles request B (in parallel)
```

### Docker — not a bare VM

- **Reproducibility:** The exact `scikit-learn==1.4.2` and `xgboost==2.0.3` that trained the models are pinned in the container. No "works on my machine" failures.
- **Multi-stage build:** Builder stage installs deps; runtime stage ships only the venv. Training-only packages (torch, SHAP, matplotlib) are **never included** → image is ~1.2 GB instead of ~4 GB.
- **Portability:** Same image runs locally, on Render, on Railway, on any VPS.

### Render (Recommended) — not AWS/GCP for v1

|              | Render Free/Starter    | AWS EC2 t3.small                |
| ------------ | ---------------------- | ------------------------------- |
| Monthly cost | $0–$7                  | ~$16                            |
| Setup time   | 5 min (GitHub connect) | 45 min                          |
| Auto-deploy  | ✅ on git push         | ❌ manual                       |
| HTTPS        | ✅ auto                | ❌ must configure               |
| Cold starts  | Yes (free tier)        | No                              |
| **Verdict**  | ✅ Best for v1         | Use when traffic > 1000 req/day |

---

## 2. System Architecture

```mermaid
graph TD
    subgraph Edge ["Edge Hardware"]
        ESP["ESP8266 / IoT Sensor\nMQ-2, DHT11, PMS5003"]
    end

    subgraph API ["Rapid Response API — Docker Container"]
        direction TB
        NGINX["Nginx\nReverse Proxy\nrate limiting + TLS"]
        GUN["Gunicorn\nProcess Manager"]
        W1["Uvicorn Worker 1"]
        W2["Uvicorn Worker 2"]
        STATE["app.state.models\nin-memory singleton"]

        NGINX --> GUN
        GUN --> W1
        GUN --> W2
    end

    subgraph Routes ["API Routes"]
        R1["POST /api/v1/predict/iot\nFold A — XGBoost"]
        R2["POST /api/v1/predict/historical\nFold B — RandomForest"]
        R3["POST /api/v1/predict/convergence\nPRIMARY — Fused Output"]
        RH["GET /health\nLiveness probe"]
    end

    subgraph Artifacts ["Model Artifacts"]
        MA["PRODUCTION_iot_fire_model.pkl\nXGBoost, 308 KB"]
        MB["PRODUCTION_response_model.pkl\nRandomForest, 17.8 MB"]
        MC["FoldBPreprocessor\nNeighbourhood CSVs"]
    end

    ESP -- "POST sensor readings" --> R3
    Dashboard["Civil Defense Dashboard"] -- "POST incident context" --> R3
    R3 --> STATE
    STATE --> MA
    STATE --> MB
    STATE --> MC
    R3 -- "fused_risk_probability\nrisk_status, alert_triggered" --> Dashboard
```

---

## 3. Request / Response Flow (Convergence Endpoint)

```
Client  →  POST /api/v1/predict/convergence
           │
           ├─ Pydantic validates IoTTelemetry + IncidentContext  (422 if invalid)
           ├─ get_models() dependency injects app.state.models   (zero disk I/O)
           │
           ├─ FOLD A ────────────────────────────────────────────
           │   _build_iot_df()         → align columns to XGBoost feature list
           │   iot_model.predict_proba() → iot_prob  (0–1)
           │
           ├─ FOLD B ────────────────────────────────────────────
           │   _build_hist_df()             → raw DataFrame
           │   FoldBPreprocessor.preprocess() → temporal + geo + equipment
           │   hist_model.predict()         → hist_score (0–10, clipped)
           │
           ├─ CONVERGENCE ──────────────────────────────────────
           │   fuse_risk(iot_prob, hist_score, w=0.35/0.65) → fused_prob
           │   get_risk_status(fused_prob) → "Low" | "Medium" | "High"
           │   alert = (status == "High") OR (iot_prob >= threshold)
           │
           └─ Returns ConvergencePredictResponse JSON
```

---

## 4. API Endpoints Reference

| Method | Path                          | Description                  | Consumer           |
| ------ | ----------------------------- | ---------------------------- | ------------------ |
| `GET`  | `/health`                     | Liveness probe               | Docker / cloud     |
| `GET`  | `/`                           | Service info + doc links     | Browser            |
| `GET`  | `/docs`                       | Swagger UI (interactive)     | Developer          |
| `POST` | `/api/v1/predict/iot`         | Fold A — IoT alarm only      | ESP8266            |
| `POST` | `/api/v1/predict/historical`  | Fold B — civil defense score | Batch analytics    |
| `POST` | `/api/v1/predict/convergence` | **★ Full fused prediction**  | Dashboard + alerts |

### Example — Convergence Request Body

```json
{
  "iot_telemetry": {
    "UTC": 1654736513.0,
    "Temperature[C]": 9.33,
    "Humidity[%]": 63.11,
    "TVOC[ppb]": 0.0,
    "eCO2[ppm]": 400.0,
    "Raw H2": 13457.0,
    "Raw Ethanol": 20348.0,
    "Pressure[hPa]": 939.19,
    "PM1.0": 2.07,
    "PM2.5": 2.15,
    "NC0.5": 14.24,
    "NC1.0": 2.22,
    "NC2.5": 0.05,
    "CNT": 3182.0
  },
  "incident_context": {
    "neighbourhood_name": "Edmonton South Central East",
    "latitude": 53.535,
    "longitude": -113.485,
    "dispatch_datetime": "2026-07-15 14:00:00",
    "response_code": "A",
    "event_type_group": "Fire"
  }
}
```

### Example — Convergence Response

```json
{
  "iot_probability": 0.8812,
  "historical_risk_score": 5.07,
  "fused_risk_probability": 0.6413,
  "risk_status": "High",
  "alert_triggered": true
}
```

---

## 5. New File Structure

```
Rapid Response/
├── api/
│   ├── __init__.py
│   ├── main.py              ← FastAPI app, middleware, routers
│   ├── dependencies.py      ← Model singleton (lifespan + DI)
│   ├── schemas.py           ← All Pydantic request/response models
│   ├── requirements.txt     ← Production-only deps (no torch/SHAP)
│   ├── routers/
│   │   ├── predict.py       ← /iot, /historical, /convergence
│   │   └── health.py        ← /health, /
│   └── tests/
│       └── test_api.py      ← 18 integration tests
├── deploy/
│   └── nginx.conf           ← Rate limiting + proxy config
├── Dockerfile               ← Multi-stage build
├── docker-compose.yml       ← API + optional Nginx
├── .dockerignore
└── .env.example
```

---

## 6. Step-by-Step Deployment Guide

### Phase 1 — Local (No Docker)

```powershell
# Activate your environment
.\rapid_env\Scripts\activate

# Install API dependencies
python -m pip install fastapi "uvicorn[standard]"  httpx

# Run the dev server (auto-reload on code changes)
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

# Open Swagger UI in browser
start http://localhost:8000/docs

# Run the test suite
pytest api/tests/ -v
```

### Phase 2 — Docker (Local Validation)

```powershell
# Build the production image
docker build -t rapid-response-api .

# Run standalone
docker run -p 8000:8000 rapid-response-api

# Or via Docker Compose (API + Nginx)
docker compose --profile production up --build

# Smoke test
curl http://localhost:8000/health
```

### Phase 3 — Deploy to Render

> [!IMPORTANT]
> Render auto-deploys from GitHub — push your code first.

1. **render.com** → **New → Web Service**
2. Connect your GitHub repo
3. Configure:
   - **Runtime:** `Docker`
   - **Dockerfile path:** `./Dockerfile`
   - **Instance type:** Starter ($7/mo) — free tier has cold starts
4. Add environment variables from `.env.example`
5. Click **Deploy** → get `https://rapid-response-api.onrender.com`

### Phase 4 — Railway (Alternative — $5 credit/month free)

```bash
npm install -g @railway/cli
railway login
railway init
railway up
```

---

## 7. Key Design Decisions & Rationale

### Load models in `lifespan`, never per-request

The RandomForest artifact is **17.8 MB**. `joblib.load()` takes ~800ms on cold disk. At 10 req/s, per-request loading would consume **8 CPU-seconds per wall-second** — the service collapses immediately. The `lifespan` pattern loads everything once into `app.state`; every subsequent request is a pure in-memory lookup with no I/O.

### Pydantic aliases for `Temperature[C]`

The XGBoost model was trained with bracket-style column names (`Temperature[C]`). Pydantic aliases let the API accept clean JSON (`Temperature_C`) while internally reconstructing the exact training column names — no preprocessing drift between training and serving.

### Fusion weights: 35% IoT + 65% Historical

IoT readings are real-time but noisy (single-point, sensor drift). The Civil Defense historical model encodes neighbourhood fire recurrence, temporal patterns, and equipment context — a structurally richer signal. The 65/35 split gives more authority to structural risk while still reacting to live sensor spikes.

### SHAP is excluded from the API

`TreeExplainer` on a 100-tree Random Forest takes **2–5 seconds** per sample. This is incompatible with a sub-200ms real-time alert API. SHAP belongs in the evaluation pipeline only. For API-level explainability, pre-compute SHAP values offline and serve them from a lookup table by neighbourhood.

### 2 Gunicorn workers

Formula: `(2 × vCPU) + 1`. On Render Starter (1 vCPU) that's 3; we use 2 conservatively to leave headroom for the OS and Docker. Scale horizontally — add more workers or replica containers — as traffic grows.

---

## 8. Scaling Path

| Stage               | Platform                         | Cost            | Capacity     |
| ------------------- | -------------------------------- | --------------- | ------------ |
| **v1 – Today**      | Render Starter / Railway         | $0–$7/mo        | ~50 req/min  |
| **v2 – Growth**     | Render Standard, 4 workers       | $25/mo          | ~500 req/min |
| **v3 – Scale**      | GCP Cloud Run (autoscale)        | Pay-per-request | Unlimited    |
| **v4 – Enterprise** | GKE + HPA + Redis response cache | Custom          | Unlimited    |

> [!TIP]
> The Docker image you already built works on Cloud Run **without any changes**. Cloud Run is the natural next step — serverless, autoscales to zero, HTTPS native, pay-per-request billing.

---

## 9. Pre-Launch Security Checklist

- [ ] Add `X-API-Key` middleware to protect non-public prediction endpoints
- [ ] Restrict `CORS allow_origins` from `"*"` to your dashboard domain
- [ ] Confirm HTTPS is enabled (Render/Railway handle this automatically)
- [ ] Verify Nginx `limit_req` is active (50 req/s sustained, 100 burst)
- [ ] Rotate ESP8266 webhook secret on a schedule
- [ ] Route logs to a cloud sink (Papertrail, Logtail, GCP Cloud Logging)
