# 🔥 Rapid Response: Fire Risk Prediction Architecture

## 1. Evolution of the Architecture (V1 ➡️ V2)

### V1: The Simulated Prototype (Legacy)
The initial framework was built as a monolithic proof-of-concept. It relied on statistically generated synthetic data to map IoT sensor readings (temperature, humidity, smoke) directly alongside historical features. 
*   **Why we moved away:** Real-world datasets present independent complexities. Real-time IoT edge detection requires distinct features and models compared to historical geospatial risk analysis. Fusing them at the raw data level created artificial dependencies and limited the deployment options.

### V2: The Two-Fold Parallel Pipeline (Current)
To bridge the gap between edge hardware and cloud-based urban planning, the architecture was completely decoupled into two specialized streams (**Fold A** and **Fold B**) that process real, empirical datasets independently before converging into a final dashboard.

---

## 2. The Two-Fold Architecture

| Fold | Focus | Data Source | Model Type | Deployment Target | Output |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Fold A** | IoT Real-Time Detection | Kaggle Smoke Dataset (~62k rows) | Binary Classifier (RF/XGB/LGBM) | ESP8266 Edge Device (ONNX) | `sensor_fire_prob` (0–1) |
| **Fold B** | Historical Civil Defense Risk | Edmonton Fire Response (933k rows) | Regressor (HDBMS-selected) | Server-side inference pipeline | `hist_risk_score` (0–10) |

### 🅰️ Fold A: IoT Real-Time Edge Detection
*   **Objective:** Immediate binary detection of fire outbreaks based on environmental telemetry.
*   **Requirements:** Must prioritize **Recall (≥95%)** to ensure no actual fire events are missed, even at the cost of some false alarms.
*   **Metrics:** TVOC (Total Volatile Organic Compounds), eCO2 (equivalent CO2), Raw H2 (Hydrogen), Temperature, Humidity, Pressure, PM1.0 (Particulate Matter <1.0µm), PM2.5 (Particulate Matter <2.5µm).

### 🅱️ Fold B: Historical Risk Engine
*   **Objective:** Macro-level urban planning and resource allocation. Calculates a continuous risk score per neighbourhood.
*   **Requirements:** Needs to account for event likelihood $P(E)$, late response likelihood $P(LE|E)$, Service Proximity (Haversine distance to stations), and historical cyclicality.
*   **Metrics:** Temporal (seasonality, time of day), Geospatial (distance to city centre), and Equipment rules extraction.

### 🔀 Convergence Layer (Risk Fusion)
*   **Objective:** Merges the immediate telemetry (`sensor_fire_prob`) with the baseline geographic risk (`hist_risk_score`) to produce a final `Multi-Level Risk Status` (Low/Medium/High) and trigger hardware relays.

---

## 3. HDBMS (Hybrid Dynamic Best Model Selection)

Instead of relying on a single static algorithm, Rapid Response utilizes **HDBMS** to dynamically train and promote the absolute best model based on the current data state.

*   **Fold A Selection:** Evaluates Logistic Regression, Random Forest, XGBoost, LightGBM, and MLPs. It selects the model with the highest **AUC** and automatically calibrates the decision threshold to strictly enforce the ≥95% Recall rule.
*   **Fold B Selection:** Evaluates Linear Regression, Ridge, RF Regressor, XGB Regressor, LGBM Regressor, and MLP Regressor using TimeSeriesSplit (10 folds). It promotes the model with the highest custom composite score:
    > `Score = R² - (0.4 × RMSE) - (0.2 × CV_Std_Deviation)`

---

## 4. Phase-by-Phase Execution Plan

The project is governed by a strict phase execution timeline:

### Fold A Phases (IoT)
*   **Phase A1:** Data Acquisition & Hardware Mapping.
*   **Phase A2:** Model Training & HDBMS Auto-Selection.
*   **Phase A3:** Threshold Calibration (Optimization for Edge Deployment).
*   **Phase A4:** ONNX Export for ESP8266 Microcontrollers.

### Fold B Phases (Historical)
*   **Phase B1:** Ingestion & Quality Audit (933k rows).
*   **Phase B2:** Risk Score Computation ($P(E) \times P(LE|E) \times (1/SP)$).
*   **Phase B3:** Advanced Feature Engineering (Temporal, Geospatial, NLP Equipment parsing).
*   **Phase B4:** Time-Based Split (Train ≤ 2023, Test > 2023).
*   **Phase B5:** HDBMS Regressor Selection & Cross-Validation.
*   **Phase B6:** Interpretability & Feature Importance (SHAP values).

### Convergence Phases
*   **Phase C1:** Dashboarding & Web API integration.
*   **Phase C2:** Risk Fusion mapping rules.

---

## 5. Setup & Execution Guide

To run the Rapid Response setup and see the final results, follow these steps in order:

### 5.1 Environment Activation
Ensure the virtual environment is active to access all dependencies (`papermill`, `xgboost`, `shap`, etc.):
```powershell
.\rapid_env\Scripts\activate
```

### 5.2 Data Preparation & Model Training
The core of the pipeline is handled by the automated notebook. This processes the raw 933k records, eliminates data leakage, and runs the HDBMS engine to select the best model.
1. Open **`load_preprocess.ipynb`**.
2. Run all cells (this will take 5–10 minutes).
3. **Outcome:** Training artifacts, encoders, and the winning model (`PRODUCTION_response_model.pkl`) will be saved in `outputs/models/`.

### 5.3 Model Evaluation & SHAP Interpretability
Generate the performance metrics and visual feature importance plots.
```powershell
python src/fold_b/evaluate.py
```
*   **Outcome:** Review the residual plots and SHAP beeswarm charts in `outputs/plots/`. 
*   **Report:** A comprehensive summary is automatically updated in `outputs/reports/final_model_report.md`.

### 5.4 Dual-Fold Convergence (Inference)
Test the end-to-end integration by fusing real-time IoT sensor data with the Historical risk engine.
```powershell
python src/convergence/engine.py
```
*   **Outcome:** This script simulates various scenarios (Normal vs. High Risk) and demonstrates the weighted risk fusion logic (35% IoT / 65% Historical) and the resulting hardware alert triggers.

### 5.5 Hardware Integration (Optional)
The inference engine includes a stub for the **ESP8266 Relay Module**. When a 'High' risk is detected, the engine can trigger a physical relay via HTTP or MQTT.



---

## 6. Model Geographic Scope & Known Limitations

> **Critical reading before deploying Rapid Response in production.**

### 6.1 Training Data Region

Rapid Response was trained on data from **Edmonton, Alberta, Canada** only:

| Fold | Dataset | Geographic Scope |
|:---|:---|:---|
| **Fold A (IoT)** | Kaggle Smoke Detection Dataset (~62k rows) | **Global** — sensor physics are universal |
| **Fold B (Historical)** | Edmonton Civil Defense Incident Records (933k rows) | **Edmonton, Canada only** |

### 6.2 Why This Is a Limitation

Fold B features are deeply rooted in Edmonton geography. For an incident in Accra, London, or Nairobi, the neighbourhood lookup finds no historical match — stats default to 0, and distance comparisons are made against Edmonton city centre (~9,000–11,000 km away). The historical component is not representative of any location outside Edmonton.

### 6.3 v1 Mitigation — Dynamic Fusion Weights

To prevent misleading outputs for global locations, the convergence engine applies **adaptive fusion weights** at inference time:

- **Within 300 km of Edmonton OR known neighbourhood:** Standard weights — 35% IoT / 65% Historical
- **Global / unknown location:** Fallback weights — 80% IoT / 20% Historical

Every `/convergence` response includes a `data_scope` transparency block:

```json
"data_scope": {
  "neighbourhood_known": false,
  "historical_data_used": false,
  "sensor_weight_applied": 0.8,
  "historical_weight_applied": 0.2,
  "model_trained_region": "Edmonton, Canada",
  "fallback_reason": "Location is 10231 km from Edmonton. Sensor-only weights applied."
}
```

For global deployments, **Fold A (IoT) is the dominant signal** — which is scientifically correct, since fire produces the same chemical signatures (CO2, VOC, particulates) worldwide.

### 6.4 v2 Roadmap — Global Model

- Retrain Fold B on a global fire incident dataset (NASA FIRMS, NFIRS, IFStar)
- Replace geospatial features with globally meaningful ones (elevation, wildfire risk zone, land-use)
- Retrain neighbourhood stats using global administrative boundaries (OpenStreetMap, GADM)

---

## 7. REST API Quick-Start Guide

### 7.1 Prerequisites

- Python 3.10+ installed
- Model artifacts present in `outputs/models/` (run training pipeline first if missing)

### 7.2 Environment Setup

```powershell
# Activate the virtual environment
.\rapid_env\Scripts\activate

# Install API dependencies (use python -m pip to bypass any broken launcher issues)
python -m pip install fastapi "uvicorn[standard]" pydantic httpx pytest
```

### 7.3 Run the API Locally

```powershell
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

| URL | Purpose |
|:---|:---|
| `http://localhost:8000/health` | Health check and model load status |
| `http://localhost:8000/docs` | **Interactive Swagger UI** |
| `http://localhost:8000/redoc` | ReDoc API reference |

### 7.4 Endpoints

| Method | Path | Description |
|:---|:---|:---|
| `GET` | `/health` | Model load status and version |
| `POST` | `/api/v1/predict/iot` | Fold A only — IoT sensor alarm |
| `POST` | `/api/v1/predict/historical` | Fold B only — historical civil defense risk |
| `POST` | `/api/v1/predict/convergence` | **Primary** — fused dual-model prediction |

### 7.5 Example: Convergence Request (Accra, Ghana)

```bash
curl -X POST http://localhost:8000/api/v1/predict/convergence \
  -H "Content-Type: application/json" \
  -d '{
    "iot_telemetry": {
      "UTC": 1654736513.0, "Temperature[C]": 9.33, "Humidity[%]": 63.11,
      "TVOC[ppb]": 0.0, "eCO2[ppm]": 400.0, "Raw H2": 13457.0,
      "Raw Ethanol": 20348.0, "Pressure[hPa]": 939.193,
      "PM1.0": 2.07, "PM2.5": 2.15, "NC0.5": 14.24,
      "NC1.0": 2.22, "NC2.5": 0.05, "CNT": 3182.0
    },
    "incident_context": {
      "neighbourhood_name": "Accra Central",
      "latitude": 5.6037, "longitude": -0.1870,
      "dispatch_datetime": "2026-07-15 14:00:00",
      "response_code": "A", "event_type_group": "Fire"
    }
  }'
```

### 7.6 Run the Test Suite

```powershell
python -m pytest api/tests/ -v
# Expected: 24 tests passing
```

Tests cover: health checks, schema validation, IoT alarm, historical scoring, convergence fusion, global location fallback weights, and Edmonton standard weights.

### 7.7 Docker Deployment

```powershell
# Build and run with Docker Compose
docker-compose up --build

# Or manually
docker build -t rapid-response-api .
docker run -p 8000:8000 --env-file .env rapid-response-api
```

> See `.env.example` for required environment variables and `deploy/nginx.conf` for the production Nginx reverse proxy configuration.
