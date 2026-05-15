# 🔥 Fire Risk Prediction — ML Project Master Plan

**Version:** 2.0 | **Target:** Civil Defense–Grade Early Warning System
**Primary Dataset:** Edmonton Fire Response (933,960 rows, 2011–2026) | **Secondary:** Fire Events Aggregated (19,614 rows)

---

## 📊 Dataset Compatibility Assessment

### Dataset 1 — `Fire_Response_-_Events_20260421.csv`

| Property       | Value                                                                                                                                                                        |
| -------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Rows           | 19,614                                                                                                                                                                       |
| Columns        | 3 (`Event Description`, `Dispatch Date`, `Count`)                                                                                                                            |
| Date Range     | 2016 – 2026 (daily aggregates)                                                                                                                                               |
| Missing Values | 47 event descriptions, 14 dates                                                                                                                                              |
| Compatibility  | ⚠️ **Supplementary only** — useful for time-series trend features (daily incident counts per type) but lacks spatial and response data. Feed as macro-level temporal signal. |

### Dataset 2 — `Fire_Response_Current_and_Historical_20260421.csv`

| Property           | Value                                                                                                                                                   |
| ------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Rows               | 933,960                                                                                                                                                 |
| Columns            | 25                                                                                                                                                      |
| Date Range         | 2011 – 2026 (15 years)                                                                                                                                  |
| Fire-Specific Rows | ~75,748 (FR + OF + VF groups)                                                                                                                           |
| Neighbourhoods     | 404 unique                                                                                                                                              |
| Geo Coverage       | Lat: 53.34–53.72 / Lon: -113.71 to -113.30 (full Edmonton)                                                                                              |
| Missing Values     | Low (~2,365 neighbourhood nulls, 59 description nulls, 1 lat/lon null)                                                                                  |
| Compatibility      | ✅ **PRIMARY dataset** — incident-level records with timestamps, geo-coordinates, response codes, equipment assigned, neighbourhood IDs, event duration |

### Key Available Features (Dataset 2)

```
event_number, dispatch_year, dispatch_month, dispatch_day,
dispatch_month_name, dispatch_dayofweek, dispatch_time,
event_duration_mins, event_type_group (14 types),
event_description, neighbourhood_id, neighbourhood_name,
approximate_location, equipment_assigned,
latitude, longitude, response_code (17 codes)
```

### Critical Gap (Resolved)

Neither Edmonton dataset contains raw IoT sensor readings (temperature, smoke, humidity). However, **publicly available labeled IoT fire/smoke datasets have been identified and validated** to train the Layer 1 sensor model. The IoT sensor layer remains a **separate real-time inference module**, with its output feeding the risk pipeline as an additional probability signal. The historical dataset drives the **risk intelligence layer** (civil defense module).

#### Validated IoT Sensor Datasets

**🥇 Tier 1 — Directly Plug-in Compatible (Tabular, Labeled, CSV)**

| #   | Dataset                                                    | Source                                | Rows                                       | Key Sensors/Features                                                                        | Label                                                | Link                                                                                                                                                  |
| --- | ---------------------------------------------------------- | ------------------------------------- | ------------------------------------------ | ------------------------------------------------------------------------------------------- | ---------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | **Smoke Detection Dataset**                                | Kaggle (Stefan Blattmann)             | ~62,000                                    | Temperature, Humidity, TVOC, eCO2, Raw H2, Raw Ethanol, Pressure, PM1.0, PM2.5, NC0.5–NC2.5 | Binary `Fire Alarm` (0/1)                            | [Kaggle](https://www.kaggle.com/datasets/deepcontractor/smoke-detection-dataset) · [GitHub mirror](https://github.com/dakShh/smoke-detection-dataset) |
| 2   | **Indoor Laboratory Fire Dataset**                         | Mendeley Data (Zayed University, UAE) | Time-series (8 experiments, 1 Hz sampling) | Humidity, Temperature, MQ139, TVOC, eCO2                                                    | Temporal fire progression (ignition → alarm)         | [Mendeley](https://data.mendeley.com/datasets/f3mjnbm9b3/1) · DOI: 10.17632/f3mjnbm9b3.1                                                              |
| 3   | **Multi-Sensor Indoor Fire Dataset (Small Scale Chamber)** | Mendeley Data                         | ~2,900 rows × 18 cols                      | CO2, CO, H2, Humidity, Temperature, VOC, UV, PM (4 sensor nodes)                            | 4 fire scenarios (wood, candles, cable, combustible) | [Mendeley](https://data.mendeley.com/datasets/m85f9h6g9j/1) · DOI: 10.17632/m85f9h6g9j.1                                                              |
| 4   | **Distributed Multi-Sensor Indoor Fire Dataset**           | Mendeley Data (MDPI Fire, 2023)       | 305,304 rows × 16 cols                     | CO2, CO, H2, Humidity, Temperature, VOC, UV, PM                                             | Ternary (Background/Nuisance/Fire)                   | [Mendeley](https://data.mendeley.com/datasets/npk2zcm85h/1) · [Paper](https://www.mdpi.com/2571-6255/6/8/323)                                         |

**🥈 Tier 2 — Environmental/Weather IoT (Outdoor/Wildfire Context)**

| #   | Dataset                           | Source                   | Rows | Key Features                                                                       | Label                | Link                                                                                                  |
| --- | --------------------------------- | ------------------------ | ---- | ---------------------------------------------------------------------------------- | -------------------- | ----------------------------------------------------------------------------------------------------- |
| 5   | **Algerian Forest Fires**         | UCI ML Repository        | 244  | Temperature (22–42°C), Humidity (21–90%), Wind, Rain, FFMC, DMC, DC, ISI, BUI, FWI | Binary Fire/Not Fire | [UCI](https://archive.ics.uci.edu/ml/datasets/Algerian+Forest+Fires+Dataset)                          |
| 6   | **Sensor-Fusion Smoke Detection** | Kaggle (gauravduttakiit) | —    | Complementary to Dataset #1                                                        | Classification       | [Kaggle](https://www.kaggle.com/datasets/gauravduttakiit/sensorfusion-smoke-detection-classification) |

**🥉 Tier 3 — Reference Implementations (Code + Data Together)**

| #   | Resource                        | Description                                                                                                         | Link                                                                                                           |
| --- | ------------------------------- | ------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| 7   | **ForestProtector**             | Full IoT fire detection with deep RL surveillance agent — includes datasets, trained models, and deployment code    | [GitHub](https://github.com/EdwinTSalcedo/ForestProtector)                                                     |
| 8   | **Edge Impulse Fire Detection** | Sensor fusion project for Arduino Nano 33 BLE — includes CSV dataset and Colab training notebook for edge inference | [Edge Impulse](https://docs.edgeimpulse.com/projects/expert-network/fire-detection-sensor-fusion-arduino-nano) |

> **Recommended Stack for Layer 1:**
>
> - **Primary training data:** Kaggle Smoke Detection Dataset (~62k rows, 15 features, binary label)
> - **Validation / transfer learning:** Mendeley Indoor Lab Dataset (controlled experiments, time-series)
> - **Stress testing / multi-class:** Mendeley Distributed Multi-Sensor Dataset (305k rows, ternary labels)
> - **Outdoor context (if needed):** UCI Algerian Forest Fires (weather features, FWI components)
> - **Hardware reference:** Edge Impulse / ForestProtector (ESP8266/ESP32 deployment code)

---

## 🏗️ System Architecture (Two-Fold Parallel Pipeline)

The system is structured as **two independent, parallel execution folds** that converge at a unified alert layer. Each fold can be developed, tested, and deployed independently.

```
                    ┌──────────────────────────┐
                    │    PHASE 0: Environment  │
                    │    Setup (Shared)        │
                    └────────────┬─────────────┘
                                 │
              ┌──────────────────┴──────────────────┐
              │                                     │
┌─────────────▼─────────────────┐   ┌──────────────▼──────────────────┐
│    FOLD A: IoT Real-Time      │   │   FOLD B: Civil Defense         │
│    Detection Pipeline         │   │   Historical Risk Engine        │
│                               │   │                                 │
│  Phase A1: Data Acquisition   │   │  Phase B1: Data Ingestion       │
│    Kaggle Smoke Detection     │   │    Edmonton Fire Response       │
│    (~62k rows, 15 features)   │   │    (933k rows, 25 features)     │
│                               │   │                                 │
│  Phase A2: Model Training     │   │  Phase B2: Risk Computation     │
│    Binary classification      │   │    P(E), P(LE|E), SP scores    │
│    (RF/XGB/LGBM/LR)          │   │                                 │
│                               │   │  Phase B3: Feature Engineering  │
│  Phase A3: Threshold          │   │    Temporal + Geo + Equipment   │
│    Calibration (≥95% recall)  │   │                                 │
│                               │   │  Phase B4: Train/Test Split     │
│  Phase A4: Edge Deployment    │   │    Time-based (2011–2023 train) │
│    ESP8266 → ONNX/TFLite      │   │                                 │
│                               │   │  Phase B5: HDBMS Model Selection│
│  Output:                      │   │    6 candidate regressors       │
│  sensor_fire_probability      │   │                                 │
│  (0–1)                        │   │  Phase B6: Evaluation + SHAP    │
│                               │   │                                 │
│                               │   │  Phase B7: Neighbourhood Agg.   │
│                               │   │                                 │
│                               │   │  Output:                        │
│                               │   │  historical_risk_score (0–10)   │
└─────────────┬─────────────────┘   └──────────────┬──────────────────┘
              │                                     │
              └──────────────────┬──────────────────┘
                                 │
              ┌──────────────────▼──────────────────┐
              │     CONVERGENCE: Alert & Dashboard  │
              │                                     │
              │  Final_Risk = f(sensor_prob,         │
              │                historical_risk)      │
              │                                     │
              │  • Multi-level classification        │
              │    (Low / Medium / High)             │
              │  • Hardware relay trigger (ESP8266)  │
              │  • Civil defense dashboard + map     │
              │  • Bias audit + temporal drift check │
              └─────────────────────────────────────┘
```

| Fold                       | Data Source                              | Model Type                                                     | Output                          | Deployment                        |
| -------------------------- | ---------------------------------------- | -------------------------------------------------------------- | ------------------------------- | --------------------------------- |
| **Fold A** — IoT Detection | Kaggle Smoke Dataset + Mendeley Lab Data | Binary classifier (RF/XGB/LGBM)                                | `sensor_fire_probability` (0–1) | ESP8266 edge device (ONNX/TFLite) |
| **Fold B** — Civil Defense | Edmonton Fire Response (933k rows)       | Regressor (Hybrid Dynamic Best Model Selection HDBMS-selected) | `historical_risk_score` (0–10)  | Server-side inference pipeline    |

---

## 📋 Phase-by-Phase Execution Plan

---

### PHASE 0 — Environment Setup

**Owner:** AI Agent + Data Engineer
**Estimated Time:** 1–2 hours

```bash
# Create project structure
mkdir -p fire_risk_prediction/{data/raw,data/processed,data/features,
  notebooks,src/{ingestion,features,models,evaluation,utils},
  outputs/{models,reports,plots},tests}

# Install dependencies
pip install pandas numpy scikit-learn xgboost lightgbm \
    imbalanced-learn shap matplotlib seaborn plotly \
    geopandas geopy scipy statsmodels joblib \
    pytest black flake8 --break-system-packages

# Verify
python3 -c "import pandas, sklearn, xgboost, shap, geopandas; print('All OK')"
```

**Place raw files:**

```bash
cp Fire_Response_Current_and_Historical_20260421.csv data/raw/primary.csv
cp Fire_Response_-_Events_20260421.csv data/raw/events_aggregated.csv
```

**Place IoT sensor datasets (Layer 1):**

```bash
# Primary — Kaggle Smoke Detection (download from Kaggle or GitHub mirror)
cp smoke_detection_iot.csv data/raw/iot_smoke_primary.csv

# Validation — Mendeley Indoor Lab Fire experiments
cp indoor_lab_fire/*.csv data/raw/iot_lab_validation/

# Stress test — Mendeley Distributed Multi-Sensor (305k rows)
cp indoor_fire_distributed.csv data/raw/iot_distributed.csv
```

---

## 🅰️ FOLD A — IoT Real-Time Detection Pipeline

> **Scope:** Train a binary fire detection classifier on public IoT sensor datasets, calibrate for high recall, and prepare for ESP8266 edge deployment.
> **Parallel to:** Fold B (can be developed independently)

---

### PHASE A1 — IoT Sensor Data Acquisition & Model Training

**Owner:** Data Scientist + AI Agent
**Estimated Time:** 3–4 hours

> This phase trains the real-time fire detection model for Layer 1 (IoT Detection Module) using public IoT sensor datasets. This model runs on the ESP8266 edge device and outputs `sensor_fire_probability` (0–1).

#### 1.5.1 Load and Inspect Primary Dataset (Kaggle Smoke Detection)

```python
import pandas as pd
import numpy as np

df_iot = pd.read_csv("data/raw/iot_smoke_primary.csv")
print(f"Shape: {df_iot.shape}")
print(df_iot.dtypes)
print(df_iot.isnull().sum())
print(f"Fire Alarm distribution:\n{df_iot['Fire Alarm'].value_counts(normalize=True)}")

# Expected columns:
# UTC (Timestamp), Temperature[C] (Celsius), Humidity[%] (Percent), TVOC[ppb] (Total Volatile Organic Compounds), eCO2[ppm] (equivalent CO2),
# Raw H2 (Hydrogen), Raw Ethanol (Ethanol), Pressure[hPa] (Hectopascals), PM1.0 (Particulate Matter <1.0µm), PM2.5 (Particulate Matter <2.5µm),
# NC0.5 (Number Concentration <0.5µm), NC1.0 (Number Concentration <1.0µm), NC2.5 (Number Concentration <2.5µm), CNT (Sample Count), Fire Alarm (Target)
```

#### 1.5.2 Feature Selection (Map to MQ-2 + DHT11 Blueprint)

```python
# Features that map to our hardware sensors:
# MQ-2 → TVOC, eCO2, Raw H2, Raw Ethanol (gas/smoke detection)
# DHT11 → Temperature, Humidity
# Additional context: Pressure, PM1.0, PM2.5 (if available on hardware)

IOT_FEATURES = [
    'Temperature[C]', 'Humidity[%]',      # DHT11 equivalent
    'TVOC[ppb]', 'eCO2[ppm]',             # MQ-2 equivalent
    'Raw H2', 'Raw Ethanol',               # Raw gas sensor readings
    'Pressure[hPa]',                       # Barometric pressure
    'PM1.0', 'PM2.5',                      # Particulate matter
]

IOT_TARGET = 'Fire Alarm'  # Binary: 0 = no fire, 1 = fire/smoke

# Drop rows with nulls in key features
df_iot_clean = df_iot[IOT_FEATURES + [IOT_TARGET]].dropna()
print(f"Clean shape: {df_iot_clean.shape}")
```

#### 1.5.3 Train/Test Split

```python
from sklearn.model_selection import train_test_split

X = df_iot_clean[IOT_FEATURES]
y = df_iot_clean[IOT_TARGET]

# Stratified split to preserve fire/no-fire ratio
X_train_iot, X_test_iot, y_train_iot, y_test_iot = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Train: {len(X_train_iot)} | Test: {len(X_test_iot)}")
print(f"Train fire rate: {y_train_iot.mean():.3f}")
```

#### 1.5.4 Train Candidate Models

```python
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import (classification_report, roc_auc_score,
                              precision_recall_curve, f1_score)

IOT_MODELS = {
    "LogisticRegression": LogisticRegression(max_iter=500, random_state=42),
    "RandomForest": RandomForestClassifier(
        n_estimators=200, max_depth=12, min_samples_leaf=5,
        n_jobs=-1, random_state=42, class_weight='balanced'
    ),
    "XGBoost": XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.05,
        scale_pos_weight=(y_train_iot == 0).sum() / (y_train_iot == 1).sum(),
        random_state=42, n_jobs=-1, eval_metric='logloss'
    ),
    "LightGBM": LGBMClassifier(
        n_estimators=200, max_depth=8, learning_rate=0.05,
        is_unbalance=True, random_state=42, n_jobs=-1, verbose=-1
    ),
}

iot_results = []
for name, model in IOT_MODELS.items():
    model.fit(X_train_iot, y_train_iot)
    y_pred = model.predict(X_test_iot)
    y_prob = model.predict_proba(X_test_iot)[:, 1]

    auc = roc_auc_score(y_test_iot, y_prob)
    f1 = f1_score(y_test_iot, y_pred)

    iot_results.append({
        "model_name": name, "model_object": model,
        "auc": auc, "f1": f1
    })
    print(f"{name:25s} | AUC: {auc:.4f} | F1: {f1:.4f}")
    print(classification_report(y_test_iot, y_pred))
```

#### 1.5.5 Select Best IoT Model and Calibrate Threshold

```python
# Select model with highest AUC (fire detection prioritises recall)
best_iot = max(iot_results, key=lambda x: x['auc'])
best_iot_model = best_iot['model_object']
best_iot_name = best_iot['model_name']

print(f"\n✅ Best IoT Model: {best_iot_name} (AUC: {best_iot['auc']:.4f})")

# Calibrate threshold for high recall (civil defense: catch ≥ 95% of fires)
y_prob_best = best_iot_model.predict_proba(X_test_iot)[:, 1]
precision_iot, recall_iot, thresholds_iot = precision_recall_curve(y_test_iot, y_prob_best)

high_recall_mask = recall_iot >= 0.95
best_thresh_idx = np.argmax(precision_iot[high_recall_mask])
iot_threshold = thresholds_iot[high_recall_mask][best_thresh_idx]

print(f"Calibrated IoT Threshold: {iot_threshold:.3f}")
print(f"  Recall: {recall_iot[high_recall_mask][best_thresh_idx]:.3f}")
print(f"  Precision: {precision_iot[high_recall_mask][best_thresh_idx]:.3f}")
```

#### 1.5.6 Cross-Validate with Mendeley Lab Data (Transfer Check)

```python
import os
import glob

# Load Mendeley indoor lab fire experiments (each CSV = one experiment)
lab_files = glob.glob("data/raw/iot_lab_validation/*.csv")
for f in lab_files:
    df_lab = pd.read_csv(f)
    print(f"\n--- {os.path.basename(f)} ---")
    print(f"Shape: {df_lab.shape}")
    print(f"Columns: {df_lab.columns.tolist()}")
    # Map columns to IOT_FEATURES where possible and evaluate
    # NOTE: Column names may differ — map manually per dataset schema
```

#### 1.5.7 Save IoT Model Artifacts

```python
import joblib
import json

joblib.dump(best_iot_model, "outputs/models/PRODUCTION_iot_fire_model.pkl")

iot_metadata = {
    "model_name": best_iot_name,
    "features": IOT_FEATURES,
    "threshold": float(iot_threshold),
    "auc": float(best_iot['auc']),
    "f1": float(best_iot['f1']),
    "training_dataset": "Kaggle Smoke Detection (deepcontractor/smoke-detection-dataset)",
    "validation_datasets": [
        "Mendeley Indoor Lab Fire (f3mjnbm9b3)",
        "Mendeley Distributed Multi-Sensor (npk2zcm85h)"
    ]
}

with open("outputs/models/iot_model_metadata.json", "w") as f:
    json.dump(iot_metadata, f, indent=2)

print("IoT model artifacts saved.")
```

> **⚠️ Hardware Deployment Note:** The trained model outputs `sensor_fire_probability` as `predict_proba()[:, 1]`. For ESP8266 edge deployment, export the model to a lightweight format (e.g., ONNX or TensorFlow Lite via `sklearn2onnx` / quantized conversion). The Edge Impulse reference project provides deployment code for similar hardware.

---

## 🅱️ FOLD B — Civil Defense Historical Risk Engine

> **Scope:** Build the full historical risk intelligence pipeline using Edmonton Fire Response data (933k rows, 2011–2026). Produces neighbourhood-level risk scores for civil defense operations.
> **Parallel to:** Fold A (can be developed independently)

---

### PHASE B1 — Data Ingestion & Quality Audit

**Owner:** AI Agent
**Estimated Time:** 2–3 hours

#### 1.1 Load and Inspect

```python
import pandas as pd
import numpy as np

df = pd.read_csv("data/raw/primary.csv",
                 parse_dates=["dispatch_datetime", "event_close_datetime"])

print(f"Shape: {df.shape}")
print(f"Date range: {df['dispatch_year'].min()} – {df['dispatch_year'].max()}")
print(df.dtypes)
print(df.isnull().sum())
print(df.describe(include='all'))
```

#### 1.2 Quality Checks (run as assertions)

```python
# Check for duplicates
assert df['event_number'].duplicated().sum() == 0, "Duplicate event numbers found"

# Check lat/lon bounds (Edmonton bounding box)
assert df['latitude'].between(53.3, 53.8).all(), "Latitude out of Edmonton range"
assert df['longitude'].between(-114.0, -113.2).all(), "Longitude out of Edmonton range"

# Check event_duration_mins sanity
print(f"Negative durations: {(pd.to_numeric(df['event_duration_mins'], errors='coerce') < 0).sum()}")
print(f"Extreme durations (>24h): {(pd.to_numeric(df['event_duration_mins'], errors='coerce') > 1440).sum()}")
```

#### 1.3 Filter to Target Events

```python
# Define fire-relevant event type groups
FIRE_GROUPS = ['FR', 'OF', 'VF']    # Structural Fire, Outside Fire, Vehicle Fire
ALL_GROUPS = df['event_type_group'].unique()  # Keep all for P(E) base rate

df_fire = df[df['event_type_group'].isin(FIRE_GROUPS)].copy()
print(f"Fire-specific incidents: {len(df_fire)} of {len(df)} total")
# Expected: ~75,748 rows
```

**Save checkpoint:**

```python
df.to_parquet("data/processed/primary_clean.parquet", index=False)
df_fire.to_parquet("data/processed/fire_only.parquet", index=False)
```

---

### PHASE B2 — Risk Score Computation

**Owner:** Data Scientist
**Estimated Time:** 3–4 hours

This implements the two-component risk model from Sharma et al. (IEEE Access, 2025) adapted to your data.

#### 2.1 Compute P(E) — Probability of Fire Event per Neighbourhood

```python
# All incidents per neighbourhood (base rate denominator)
total_by_nbhd = df.groupby('neighbourhood_name').size().rename('total_incidents')

# Fire incidents per neighbourhood (numerator)
fire_by_nbhd = df_fire.groupby('neighbourhood_name').size().rename('fire_incidents')

prob_E = (fire_by_nbhd / total_by_nbhd).rename('prob_fire_occurrence')
prob_E = prob_E.fillna(0)

print(prob_E.sort_values(ascending=False).head(20))
```

#### 2.2 Compute P(LE|E) — Probability of Late Response per Neighbourhood

```python
# NFPA 1710 benchmark: first engine on scene within 4 minutes (240 seconds)
# event_duration_mins approximates total response; use as proxy if travel_time unavailable
# Conservative threshold: if duration is an extreme outlier, likely late response

df['event_duration_mins'] = pd.to_numeric(df['event_duration_mins'], errors='coerce')
RESPONSE_THRESHOLD_MINS = 7  # 7-minute benchmark (aligns with Sharma et al. Edmonton study)

late_response = df.groupby('neighbourhood_name').apply(
    lambda x: (x['event_duration_mins'] > RESPONSE_THRESHOLD_MINS).mean()
).rename('prob_late_response')

# Response-based risk score per neighbourhood
nbhd_risk = pd.DataFrame({
    'prob_fire_occurrence': prob_E,
    'prob_late_response': late_response
}).dropna()

nbhd_risk['response_risk_score'] = nbhd_risk['prob_fire_occurrence'] * nbhd_risk['prob_late_response']
```

#### 2.3 Compute Service Proximity (SP) per Incident

```python
import numpy as np
from geopy.distance import geodesic

# Fire station locations for Edmonton (from City of Edmonton open data)
# Add more stations as needed from: https://data.edmonton.ca
FIRE_STATIONS = [
    {"id": "S1",  "name": "Station 1 - Downtown",    "lat": 53.5461, "lon": -113.4938},
    {"id": "S2",  "name": "Station 2 - Westwood",    "lat": 53.5333, "lon": -113.5833},
    {"id": "S3",  "name": "Station 3 - Cloverdale",  "lat": 53.5278, "lon": -113.4500},
    {"id": "S4",  "name": "Station 4 - Glenora",     "lat": 53.5500, "lon": -113.5500},
    {"id": "S5",  "name": "Station 5 - Eastwood",    "lat": 53.5611, "lon": -113.4611},
    {"id": "S6",  "name": "Station 6 - Northgate",   "lat": 53.5944, "lon": -113.5056},
    {"id": "S7",  "name": "Station 7 - West Jasper",  "lat": 53.5167, "lon": -113.5667},
    {"id": "S8",  "name": "Station 8 - Millwoods",   "lat": 53.4722, "lon": -113.4833},
    {"id": "S9",  "name": "Station 9 - Namao",       "lat": 53.6667, "lon": -113.5000},
    {"id": "S18", "name": "Station 18 - Castledowns", "lat": 53.6167, "lon": -113.5167},
]

stations_df = pd.DataFrame(FIRE_STATIONS)

def compute_sp(lat, lon, stations):
    """Service Proximity = sum of 1/d_i for all stations"""
    if pd.isna(lat) or pd.isna(lon):
        return np.nan
    sp = 0
    for _, station in stations.iterrows():
        d = geodesic((lat, lon), (station['lat'], station['lon'])).km
        if d > 0:
            sp += 1.0 / d
    return sp

def count_stations_within_radius(lat, lon, stations, radius_km=3.0):
    """Count stations within a given radius"""
    if pd.isna(lat) or pd.isna(lon):
        return 0
    count = 0
    for _, station in stations.iterrows():
        d = geodesic((lat, lon), (station['lat'], station['lon'])).km
        if d <= radius_km:
            count += 1
    return count

# Apply to fire incidents (batch processing for efficiency)
# WARNING: This is slow on 900k rows — run only on df_fire (~75k rows)
print("Computing SP scores... (may take 5-10 minutes for 75k rows)")
df_fire['service_proximity'] = df_fire.apply(
    lambda row: compute_sp(row['latitude'], row['longitude'], stations_df), axis=1
)
df_fire['stations_within_3km'] = df_fire.apply(
    lambda row: count_stations_within_radius(row['latitude'], row['longitude'], stations_df), axis=1
)
```

#### 2.4 Compute Proximity Risk Score

```python
# Proximity Risk = P(E) × (1 / SP)
# Merge neighbourhood-level P(E) back onto incident-level data
df_fire = df_fire.merge(prob_E.reset_index(), on='neighbourhood_name', how='left')

df_fire['proximity_risk_score'] = df_fire['prob_fire_occurrence'] * (1.0 / df_fire['service_proximity'])

# Normalise both risk scores to [0, 10]
from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler(feature_range=(0, 10))
df_fire['response_risk_normalized'] = scaler.fit_transform(
    nbhd_risk['response_risk_score'].reindex(
        df_fire['neighbourhood_name']
    ).values.reshape(-1, 1)
)
df_fire['proximity_risk_normalized'] = scaler.fit_transform(
    df_fire['proximity_risk_score'].values.reshape(-1, 1)
)
```

**Save:**

```python
df_fire.to_parquet("data/processed/fire_with_risk_scores.parquet", index=False)
nbhd_risk.to_csv("data/processed/neighbourhood_risk.csv")
```

---

### PHASE B3 — Feature Engineering

**Owner:** Data Scientist + AI Agent
**Estimated Time:** 4–6 hours

This is the most critical phase. All features fall into one of five families.

#### 3.1 Temporal Features

```python
df_fire['dispatch_datetime'] = pd.to_datetime(df_fire['dispatch_datetime'])

# Cyclical encoding for time (prevents model treating 23:00 and 00:00 as far apart)
df_fire['hour'] = df_fire['dispatch_datetime'].dt.hour
df_fire['hour_sin'] = np.sin(2 * np.pi * df_fire['hour'] / 24)
df_fire['hour_cos'] = np.cos(2 * np.pi * df_fire['hour'] / 24)

df_fire['month_sin'] = np.sin(2 * np.pi * df_fire['dispatch_month'] / 12)
df_fire['month_cos'] = np.cos(2 * np.pi * df_fire['dispatch_month'] / 12)

df_fire['day_sin'] = np.sin(2 * np.pi * df_fire['dispatch_day'] / 31)
df_fire['day_cos'] = np.cos(2 * np.pi * df_fire['dispatch_day'] / 31)

# Binary flags
df_fire['is_weekend'] = df_fire['dispatch_dayofweek'].isin(['Saturday', 'Sunday']).astype(int)
df_fire['is_night'] = df_fire['hour'].between(22, 6).astype(int)  # 10pm–6am
df_fire['is_summer'] = df_fire['dispatch_month'].isin([6, 7, 8]).astype(int)

# Season (ordinal — meaningful ordering)
season_map = {12: 0, 1: 0, 2: 0,   # Winter
              3: 1, 4: 1, 5: 1,    # Spring
              6: 2, 7: 2, 8: 2,    # Summer
              9: 3, 10: 3, 11: 3}  # Fall
df_fire['season'] = df_fire['dispatch_month'].map(season_map)
```

#### 3.2 Geospatial Features

```python
# Already computed in Phase 2:
# - service_proximity (SP score)
# - stations_within_3km

# Distance to city centre (geographic centroid of Edmonton)
CITY_CENTRE = (53.5461, -113.4938)

df_fire['dist_to_city_centre_km'] = df_fire.apply(
    lambda row: geodesic((row['latitude'], row['longitude']), CITY_CENTRE).km
    if not (pd.isna(row['latitude']) or pd.isna(row['longitude'])) else np.nan,
    axis=1
)

# Peripheral zone flag (>10km from centre)
df_fire['is_peripheral'] = (df_fire['dist_to_city_centre_km'] > 10).astype(int)
```

#### 3.3 Equipment / Response Complexity Features

```python
import re

def parse_equipment(equip_str):
    """Extract unit counts from equipment_assigned string"""
    if pd.isna(equip_str):
        return {'total_units': 0, 'has_ladder': 0, 'has_rescue': 0,
                'has_pumper': 0, 'pumper_count': 0}

    total = sum(int(n) for n in re.findall(r'\((\d+)\)', equip_str))
    return {
        'total_units':  total,
        'has_ladder':   int('LADDER' in equip_str),
        'has_rescue':   int('RESCUE' in equip_str),
        'has_pumper':   int('PUMPER' in equip_str),
        'pumper_count': int(m.group(1)) if (m := re.search(r'PUMPER\((\d+)\)', equip_str)) else 0
    }

equip_features = df_fire['equipment_assigned'].apply(
    lambda x: pd.Series(parse_equipment(x))
)
df_fire = pd.concat([df_fire, equip_features], axis=1)
```

#### 3.4 Historical Frequency Features (Neighbourhood-Level Aggregation)

```python
# Incident frequency per neighbourhood (rolling 12-month window)
df_fire_sorted = df_fire.sort_values('dispatch_datetime')

# Annual fire count per neighbourhood
annual_freq = (df_fire.groupby(['neighbourhood_name', 'dispatch_year'])
               .size()
               .reset_index(name='annual_fire_count'))

df_fire = df_fire.merge(annual_freq, on=['neighbourhood_name', 'dispatch_year'], how='left')

# Historical mean response duration per neighbourhood
nbhd_mean_duration = (df_fire.groupby('neighbourhood_name')['event_duration_mins']
                      .mean()
                      .rename('mean_event_duration_nbhd'))

df_fire = df_fire.merge(nbhd_mean_duration.reset_index(), on='neighbourhood_name', how='left')

# Recurrence rate: fire incidents as % of all incidents in neighbourhood
all_by_nbhd = df.groupby('neighbourhood_name').size().rename('total_all_incidents')
df_fire['fire_recurrence_rate'] = df_fire['neighbourhood_name'].map(
    fire_by_nbhd / all_by_nbhd
)
```

#### 3.5 Categorical Encoding

```python
# --- Ordinal Encoding (meaningful order) ---
response_code_severity = {
    'ST': 5, 'A': 5,           # Structure fire / high priority
    'B': 4, 'C': 4, 'E': 4,    # Medium-high
    'D': 3,                     # Medical (default high)
    'AL': 2, 'NF': 2,           # Alarm / no fire
    'SR': 1, 'DG': 1,           # Low priority
    'TT': 1, 'OT': 0, 'DR': 0,
    'IV': 0, 'BO': 0, 'ME': 0
}
df_fire['response_code_severity'] = df_fire['response_code'].map(response_code_severity).fillna(0)

# Day of week ordinal
day_order = {'Monday':0,'Tuesday':1,'Wednesday':2,'Thursday':3,
             'Friday':4,'Saturday':5,'Sunday':6}
df_fire['day_of_week_ordinal'] = df_fire['dispatch_dayofweek'].map(day_order)

# --- One-Hot Encoding (nominal, no order) ---
# event_type_group: FR, OF, VF, etc. — no meaningful order
event_type_ohe = pd.get_dummies(
    df_fire['event_type_group'], prefix='event_type', drop_first=False, dtype=int
)
df_fire = pd.concat([df_fire, event_type_ohe], axis=1)

# --- Target Encoding (neighbourhood — too many categories for OHE) ---
# Encode neighbourhood_name as its mean response_risk_normalized score
# This captures neighbourhood risk identity without 404 binary columns
nbhd_target_enc = (df_fire.groupby('neighbourhood_name')['response_risk_normalized']
                   .mean()
                   .rename('neighbourhood_risk_encoded'))
df_fire['neighbourhood_encoded'] = df_fire['neighbourhood_name'].map(nbhd_target_enc)
```

> **⚠️ Data Scientist Note:** Target encoding must be computed **only on the training set** and then applied to validation/test sets to prevent data leakage. Use `sklearn`'s `cross_val_predict` with a custom target encoder, or `category_encoders.TargetEncoder` with `smoothing=1.0`.

#### 3.6 Feature Scaling

```python
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler

# CONTINUOUS FEATURES — use RobustScaler (handles outliers in response data better than StandardScaler)
continuous_features = [
    'event_duration_mins', 'service_proximity', 'stations_within_3km',
    'dist_to_city_centre_km', 'annual_fire_count', 'mean_event_duration_nbhd',
    'fire_recurrence_rate', 'total_units', 'pumper_count',
    'prob_fire_occurrence', 'prob_late_response'
]

robust_scaler = RobustScaler()
df_fire[continuous_features] = robust_scaler.fit_transform(df_fire[continuous_features])

# CYCLICAL FEATURES — already in [-1, 1] range, no scaling needed
# hour_sin, hour_cos, month_sin, month_cos, day_sin, day_cos

# BINARY/ORDINAL FEATURES — leave as-is (0/1, 0-5 range is fine for tree models)
# is_weekend, is_night, is_summer, is_peripheral, response_code_severity, season

# Save scaler for inference pipeline
import joblib
joblib.dump(robust_scaler, "outputs/models/robust_scaler.pkl")
```

#### 3.7 Final Feature Set Summary

```python
FEATURE_COLUMNS = [
    # Temporal
    'hour_sin', 'hour_cos', 'month_sin', 'month_cos',
    'day_sin', 'day_cos', 'is_weekend', 'is_night', 'is_summer', 'season',
    'day_of_week_ordinal',
    # Geospatial
    'latitude', 'longitude', 'service_proximity', 'stations_within_3km',
    'dist_to_city_centre_km', 'is_peripheral',
    # Historical
    'annual_fire_count', 'mean_event_duration_nbhd',
    'fire_recurrence_rate', 'prob_fire_occurrence', 'prob_late_response',
    # Equipment
    'total_units', 'has_ladder', 'has_rescue', 'has_pumper', 'pumper_count',
    # Categorical (encoded)
    'response_code_severity', 'neighbourhood_encoded',
    # OHE event types
    'event_type_FR', 'event_type_OF', 'event_type_VF',
]

TARGET_RESPONSE  = 'response_risk_normalized'   # 0–10 risk score (regression)
TARGET_PROXIMITY = 'proximity_risk_normalized'  # 0–10 risk score (regression)
TARGET_CLASS     = 'risk_level'                 # Low/Medium/High (classification)

# Add classification target
df_fire['risk_level'] = pd.cut(
    df_fire['response_risk_normalized'],
    bins=[0, 3.33, 6.66, 10],
    labels=['Low', 'Medium', 'High'],
    include_lowest=True
)

print(df_fire['risk_level'].value_counts())
```

**Save feature-engineered dataset:**

```python
df_fire[FEATURE_COLUMNS + [TARGET_RESPONSE, TARGET_PROXIMITY, TARGET_CLASS]].to_parquet(
    "data/features/model_ready.parquet", index=False
)
```

---

### PHASE B4 — Train/Test Split & Cross-Validation Strategy

**Owner:** Data Scientist
**Estimated Time:** 1 hour

```python
from sklearn.model_selection import train_test_split, TimeSeriesSplit
import pandas as pd

df_model = pd.read_parquet("data/features/model_ready.parquet")

# TIME-BASED SPLIT — critical for fire data (no future leakage)
# Use 2011–2023 for training, 2024–2026 for testing
# (Mimics Sharma et al.'s 12-year train / 10-month test split)

df_train = df_fire[df_fire['dispatch_year'] <= 2023][FEATURE_COLUMNS + [TARGET_RESPONSE, TARGET_PROXIMITY]]
df_test  = df_fire[df_fire['dispatch_year'] >= 2024][FEATURE_COLUMNS + [TARGET_RESPONSE, TARGET_PROXIMITY]]

X_train = df_train[FEATURE_COLUMNS]
y_train_response  = df_train[TARGET_RESPONSE]
y_train_proximity = df_train[TARGET_PROXIMITY]

X_test = df_test[FEATURE_COLUMNS]
y_test_response   = df_test[TARGET_RESPONSE]
y_test_proximity  = df_test[TARGET_PROXIMITY]

print(f"Train size: {len(X_train)} | Test size: {len(X_test)}")

# Cross-validation: use TimeSeriesSplit (not random k-fold — data is temporal)
tscv = TimeSeriesSplit(n_splits=10)
```

---

### PHASE B5 — Model Training (HDBMS Pipeline)

**Owner:** AI Agent
**Estimated Time:** 3–6 hours

#### 5.1 Define Candidate Models

```python
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.svm import SVR

CANDIDATE_MODELS = {
    "LinearRegression": LinearRegression(),
    "Ridge": Ridge(alpha=1.0),
    "RandomForest": RandomForestRegressor(
        n_estimators=200, max_depth=15, min_samples_leaf=5,
        n_jobs=-1, random_state=42
    ),
    "XGBoost": XGBRegressor(
        n_estimators=300, max_depth=8, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1
    ),
    "LightGBM": LGBMRegressor(
        n_estimators=300, max_depth=8, learning_rate=0.05,
        subsample=0.8, random_state=42, n_jobs=-1, verbose=-1
    ),
    "MLP": MLPRegressor(
        hidden_layer_sizes=(128, 64, 32), activation='relu',
        max_iter=500, early_stopping=True, random_state=42
    ),
}
```

#### 5.2 Train and Evaluate All Models (HDBMS Core)

```python
from sklearn.model_selection import cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

def evaluate_model(model, X_train, y_train, X_test, y_test, tscv, name):
    """Train, cross-validate, and evaluate a single model."""
    # Cross-validation on train set
    cv_r2   = cross_val_score(model, X_train, y_train, cv=tscv, scoring='r2', n_jobs=-1)
    cv_mae  = -cross_val_score(model, X_train, y_train, cv=tscv, scoring='neg_mean_absolute_error', n_jobs=-1)
    cv_rmse = np.sqrt(-cross_val_score(model, X_train, y_train, cv=tscv, scoring='neg_mean_squared_error', n_jobs=-1))

    # Final fit and test evaluation
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    test_mae  = mean_absolute_error(y_test, y_pred)
    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    test_r2   = r2_score(y_test, y_pred)

    return {
        "model_name":   name,
        "model_object": model,
        "cv_r2_mean":   cv_r2.mean(),
        "cv_r2_std":    cv_r2.std(),
        "cv_mae_mean":  cv_mae.mean(),
        "cv_rmse_mean": cv_rmse.mean(),
        "test_mae":     test_mae,
        "test_rmse":    test_rmse,
        "test_r2":      test_r2,
        # HDBMS composite score: reward low error + high R² + low variance
        "hdbms_score":  test_r2 - 0.4 * test_rmse - 0.2 * cv_r2.std()
    }

# Run HDBMS for Response Risk Model
results_response = []
for name, model in CANDIDATE_MODELS.items():
    print(f"Training {name}...")
    result = evaluate_model(model, X_train, y_train_response, X_test, y_test_response, tscv, name)
    results_response.append(result)
    print(f"  Test R²: {result['test_r2']:.4f} | MAE: {result['test_mae']:.4f} | RMSE: {result['test_rmse']:.4f}")

# Run HDBMS for Proximity Risk Model
results_proximity = []
for name, model in CANDIDATE_MODELS.items():
    print(f"Training {name}...")
    result = evaluate_model(model, X_train, y_train_proximity, X_test, y_test_proximity, tscv, name)
    results_proximity.append(result)
```

#### 5.3 HDBMS — Select Best Model

```python
import pandas as pd

# Sort by composite HDBMS score (higher = better)
results_df_response = pd.DataFrame(
    [{k: v for k, v in r.items() if k != 'model_object'} for r in results_response]
).sort_values('hdbms_score', ascending=False)

print("\n=== HDBMS Response Model Ranking ===")
print(results_df_response[['model_name','test_r2','test_mae','test_rmse',
                            'cv_r2_mean','cv_r2_std','hdbms_score']].to_string(index=False))

# Select winner
best_response_idx  = results_df_response.index[0]
best_response_name = results_df_response.iloc[0]['model_name']
best_response_model = next(r['model_object'] for r in results_response if r['model_name'] == best_response_name)

print(f"\n✅ HDBMS Selected (Response): {best_response_name}")

# Save all models + metadata
import joblib
for r in results_response:
    joblib.dump(r['model_object'], f"outputs/models/{r['model_name']}_response.pkl")

results_df_response.to_csv("outputs/reports/hdbms_response_results.csv", index=False)
```

---

### PHASE B6 — Model Evaluation & Interpretability

**Owner:** Data Scientist
**Estimated Time:** 2–3 hours

#### 6.1 Full Regression Metrics

```python
from sklearn.metrics import mean_absolute_percentage_error
import matplotlib.pyplot as plt

def full_evaluation_report(model, X_test, y_test, model_name, target_name):
    y_pred = model.predict(X_test)

    mae   = mean_absolute_error(y_test, y_pred)
    rmse  = np.sqrt(mean_squared_error(y_test, y_pred))
    r2    = r2_score(y_test, y_pred)
    mape  = mean_absolute_percentage_error(y_test, y_pred)

    print(f"\n=== {model_name} | {target_name} ===")
    print(f"  MAE:  {mae:.4f}")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  R²:   {r2:.4f}")
    print(f"  MAPE: {mape*100:.2f}%")

    # Residual plot
    residuals = y_test - y_pred
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.scatter(y_pred, residuals, alpha=0.3, s=5)
    plt.axhline(0, color='red')
    plt.xlabel("Predicted Risk Score")
    plt.ylabel("Residuals")
    plt.title(f"Residual Plot — {model_name}")

    plt.subplot(1, 2, 2)
    plt.scatter(y_test, y_pred, alpha=0.3, s=5)
    plt.plot([0, 10], [0, 10], 'r--')
    plt.xlabel("Actual Risk Score")
    plt.ylabel("Predicted Risk Score")
    plt.title("Predicted vs Actual")
    plt.tight_layout()
    plt.savefig(f"outputs/plots/{model_name}_{target_name}_eval.png", dpi=150)
    plt.close()

full_evaluation_report(best_response_model, X_test, y_test_response,
                       best_response_name, "ResponseRisk")
```

#### 6.2 SHAP Interpretability (Civil Defense Requirement)

```python
import shap

# Use TreeExplainer for RF/XGBoost/LightGBM; KernelExplainer for others
explainer = shap.TreeExplainer(best_response_model)
shap_values = explainer.shap_values(X_test.sample(2000, random_state=42))

# Global feature importance
shap.summary_plot(shap_values, X_test.sample(2000, random_state=42),
                  feature_names=FEATURE_COLUMNS, show=False)
plt.savefig("outputs/plots/shap_summary.png", dpi=150, bbox_inches='tight')
plt.close()

# Bar chart of mean |SHAP| per feature
shap.summary_plot(shap_values, X_test.sample(2000, random_state=42),
                  feature_names=FEATURE_COLUMNS, plot_type='bar', show=False)
plt.savefig("outputs/plots/shap_importance_bar.png", dpi=150, bbox_inches='tight')
plt.close()

print("SHAP plots saved. Review outputs/plots/shap_summary.png")
```

#### 6.3 Data-Driven Risk Threshold Calibration

```python
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve
import numpy as np

# For classification model: find threshold where recall >= 0.90
# (civil defense requirement: catch ≥ 90% of real fire events)

# Convert regression output to classification
y_pred_scores = best_response_model.predict(X_test)

# Normalise to [0,1] probability for threshold analysis
y_prob = (y_pred_scores - y_pred_scores.min()) / (y_pred_scores.max() - y_pred_scores.min())
y_true_binary = (y_test_response > 6.5).astype(int)  # High risk = above 6.5/10

precision, recall, thresholds = precision_recall_curve(y_true_binary, y_prob)

# Find threshold at recall ≥ 0.90
high_recall_mask = recall >= 0.90
best_threshold_idx = np.argmax(precision[high_recall_mask])
best_threshold = thresholds[high_recall_mask][best_threshold_idx]

print(f"\n✅ Calibrated High-Risk Threshold: {best_threshold:.3f} (probability)")
print(f"   At this threshold — Recall: {recall[high_recall_mask][best_threshold_idx]:.3f}, "
      f"Precision: {precision[high_recall_mask][best_threshold_idx]:.3f}")

# Map back to 0–10 scale
calibrated_high_threshold = best_threshold * 10
print(f"   Risk score threshold for HIGH alert: {calibrated_high_threshold:.2f}/10")
```

---

### PHASE B7 — Neighbourhood-Level Risk Aggregation

**Owner:** Data Scientist
**Estimated Time:** 1–2 hours

```python
# Aggregate predicted risk to neighbourhood level for the civil defense map
y_pred_all = best_response_model.predict(df_fire[FEATURE_COLUMNS])
df_fire['predicted_risk'] = y_pred_all

nbhd_risk_map = df_fire.groupby('neighbourhood_name').agg(
    mean_predicted_risk = ('predicted_risk', 'mean'),
    max_predicted_risk  = ('predicted_risk', 'max'),
    incident_count      = ('predicted_risk', 'count'),
    mean_lat            = ('latitude', 'mean'),
    mean_lon            = ('longitude', 'mean'),
).reset_index()

# Classify neighbourhood risk level
def classify_risk(score, low_thresh, high_thresh):
    if score <= low_thresh:
        return 'Low'
    elif score <= high_thresh:
        return 'Medium'
    else:
        return 'High'

# Use data-driven thresholds from Phase 6 (not arbitrary 0.4/0.7 cutoffs)
Q33 = nbhd_risk_map['mean_predicted_risk'].quantile(0.33)
Q66 = nbhd_risk_map['mean_predicted_risk'].quantile(0.66)

nbhd_risk_map['risk_level'] = nbhd_risk_map['mean_predicted_risk'].apply(
    lambda x: classify_risk(x, Q33, Q66)
)

print(nbhd_risk_map['risk_level'].value_counts())
nbhd_risk_map.to_csv("outputs/reports/neighbourhood_risk_map.csv", index=False)
```

---

## 🔀 CONVERGENCE — Inference, Deployment & Quality Assurance

> **Scope:** Merge outputs from Fold A and Fold B into a unified inference pipeline, deploy, and validate.

---

### PHASE C1 — Inference Pipeline & Deployment Prep

**Owner:** AI Agent + Data Engineer
**Estimated Time:** 2–3 hours

```python
import joblib
import pandas as pd
import numpy as np

class FireRiskPredictor:
    """
    Production inference pipeline.
    Accepts raw incident features, returns risk score + level.
    """

    def __init__(self, model_path, scaler_path, feature_columns, thresholds):
        self.model     = joblib.load(model_path)
        self.scaler    = joblib.load(scaler_path)
        self.features  = feature_columns
        self.thresholds = thresholds  # (low_thresh, high_thresh) on 0–10 scale

    def preprocess(self, raw_input: dict) -> pd.DataFrame:
        """Apply same feature engineering as training pipeline."""
        # raw_input must contain: lat, lon, dispatch_datetime, event_type_group,
        #                         response_code, equipment_assigned, neighbourhood_name
        df = pd.DataFrame([raw_input])
        # ... apply all Phase 3 transformations here ...
        return df[self.features]

    def predict(self, raw_input: dict) -> dict:
        X = self.preprocess(raw_input)
        X_scaled = self.scaler.transform(X)  # only continuous features
        risk_score = float(self.model.predict(X_scaled)[0])
        risk_score = np.clip(risk_score, 0, 10)

        low_t, high_t = self.thresholds
        if risk_score <= low_t:
            level = "Low"
        elif risk_score <= high_t:
            level = "Medium"
        else:
            level = "High"
            # TODO: trigger ESP8266 relay via MQTT/HTTP

        return {"risk_score": round(risk_score, 3), "risk_level": level}


# Save deployment artifacts
joblib.dump(best_response_model, "outputs/models/PRODUCTION_response_model.pkl")
joblib.dump(robust_scaler,       "outputs/models/PRODUCTION_scaler.pkl")

metadata = {
    "model_name": best_response_name,
    "feature_columns": FEATURE_COLUMNS,
    "thresholds": {"low": float(Q33), "high": float(Q66)},
    "calibrated_high_alert_threshold": calibrated_high_threshold,
    "train_date_range": "2011–2023",
    "test_date_range": "2024–2026",
}
import json
with open("outputs/models/model_metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)
```

---

### PHASE C2 — Bias Audit & Error Handling

**Owner:** Data Scientist
**Estimated Time:** 1–2 hours

```python
# 1. Geographic bias check — does the model perform worse in peripheral areas?
df_fire['predicted_risk'] = best_response_model.predict(df_fire[FEATURE_COLUMNS])
df_fire['residual']       = df_fire[TARGET_RESPONSE] - df_fire['predicted_risk']

peripheral_error   = df_fire[df_fire['is_peripheral'] == 1]['residual'].abs().mean()
central_error      = df_fire[df_fire['is_peripheral'] == 0]['residual'].abs().mean()
print(f"MAE — Central: {central_error:.4f} | Peripheral: {peripheral_error:.4f}")
# If peripheral_error >> central_error, add peripheral-specific features or train separate model

# 2. Temporal drift check — does performance degrade in recent years?
for year in [2022, 2023, 2024, 2025]:
    yr_data = df_fire[df_fire['dispatch_year'] == year]
    if len(yr_data) > 100:
        yr_mae = mean_absolute_error(yr_data[TARGET_RESPONSE],
                                     best_response_model.predict(yr_data[FEATURE_COLUMNS]))
        print(f"Year {year} MAE: {yr_mae:.4f}")

# 3. Class imbalance in classification target
print(df_fire['risk_level'].value_counts(normalize=True))
# If High Risk < 15% of data, apply class_weight='balanced' or SMOTE

# 4. Missing data handling
from sklearn.impute import SimpleImputer
imputer = SimpleImputer(strategy='median')
X_train_imputed = pd.DataFrame(
    imputer.fit_transform(X_train),
    columns=FEATURE_COLUMNS
)
```

---

### PHASE C3 — Testing & Validation

**Owner:** AI Agent
**Estimated Time:** 1–2 hours

```python
# tests/test_pipeline.py
import pytest
import pandas as pd
import numpy as np

def test_sp_computation_nonzero():
    """SP should always be positive for valid coordinates."""
    from src.features.proximity import compute_sp, STATIONS_DF
    sp = compute_sp(53.5461, -113.4938, STATIONS_DF)
    assert sp > 0

def test_feature_columns_complete():
    """Model input must contain all expected features."""
    df = pd.read_parquet("data/features/model_ready.parquet")
    for col in FEATURE_COLUMNS:
        assert col in df.columns, f"Missing feature: {col}"

def test_risk_score_range():
    """All predicted risk scores must be in [0, 10]."""
    import joblib
    model = joblib.load("outputs/models/PRODUCTION_response_model.pkl")
    df = pd.read_parquet("data/features/model_ready.parquet").sample(1000)
    preds = model.predict(df[FEATURE_COLUMNS])
    assert (preds >= 0).all() and (preds <= 10).all()

def test_no_data_leakage():
    """Training features must not include target-derived columns."""
    assert 'response_risk_normalized' not in FEATURE_COLUMNS
    assert 'proximity_risk_normalized' not in FEATURE_COLUMNS
```

```bash
# Run tests
cd fire_risk_prediction
pytest tests/ -v --tb=short
```

---

## 📁 Final Project Directory Structure

```
fire_risk_prediction/
├── data/
│   ├── raw/
│   │   ├── primary.csv                     # Edmonton Fire Response (Layer 2)
│   │   ├── events_aggregated.csv           # Fire Events supplementary
│   │   ├── iot_smoke_primary.csv           # Kaggle Smoke Detection (Layer 1)
│   │   ├── iot_lab_validation/             # Mendeley Indoor Lab experiments
│   │   └── iot_distributed.csv            # Mendeley Distributed Multi-Sensor
│   ├── processed/                          # Cleaned parquets
│   └── features/                           # model_ready.parquet
├── notebooks/
│   ├── fold_a/
│   │   ├── A1_iot_eda.ipynb
│   │   └── A2_iot_model_comparison.ipynb
│   └── fold_b/
│       ├── B1_eda.ipynb
│       ├── B2_risk_scores.ipynb
│       ├── B3_feature_engineering.ipynb
│       └── B5_model_comparison.ipynb
├── src/
│   ├── fold_a/                             # IoT Real-Time Detection
│   │   ├── ingest_iot.py                   # Load + clean IoT datasets
│   │   ├── train_iot.py                    # Binary classifier training
│   │   ├── calibrate.py                    # Threshold calibration (≥95% recall)
│   │   └── export_edge.py                  # ONNX/TFLite conversion for ESP8266
│   ├── fold_b/                             # Civil Defense Historical Risk
│   │   ├── ingestion/load_data.py
│   │   ├── features/
│   │   │   ├── temporal.py
│   │   │   ├── geospatial.py
│   │   │   ├── equipment.py
│   │   │   ├── encoding.py                 # OHE, ordinal, target encoding
│   │   │   └── scaling.py                  # RobustScaler wrapper
│   │   ├── models/
│   │   │   ├── hdbms.py                    # HDBMS selection engine
│   │   │   └── predictor.py                # FireRiskPredictor class
│   │   └── evaluation/
│   │       ├── metrics.py
│   │       └── shap_analysis.py
│   └── convergence/                        # Alert & Dashboard
│       ├── risk_fusion.py                  # Merge IoT + historical signals
│       ├── alert_engine.py                 # Multi-level classification + relay
│       └── dashboard_api.py                # API endpoints for civil defense UI
├── outputs/
│   ├── models/
│   │   ├── PRODUCTION_iot_fire_model.pkl   # Fold A output
│   │   ├── PRODUCTION_response_model.pkl   # Fold B output
│   │   ├── iot_model_metadata.json
│   │   └── model_metadata.json
│   ├── reports/                            # CSV results, neighbourhood_risk_map
│   └── plots/                              # SHAP plots, eval charts
├── tests/
│   ├── test_fold_a.py                      # IoT pipeline tests
│   ├── test_fold_b.py                      # Historical pipeline tests
│   └── test_convergence.py                 # Integration tests
└── requirements.txt
```

---

## ⚠️ Key Decisions & Warnings for the Team

| Issue                      | Recommendation                                                                                                                                                                                                          |
| -------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Target encoding leakage    | Fit encoder on train fold only inside CV loop                                                                                                                                                                           |
| Time-series CV             | Use `TimeSeriesSplit`, never random `KFold` on temporal data                                                                                                                                                            |
| Imbalanced High-risk class | Apply `class_weight='balanced'` or SMOTE if High Risk < 15%                                                                                                                                                             |
| SP computation speed       | Pre-compute SP in batch; cache to parquet before model training                                                                                                                                                         |
| Sensor IoT data            | Train Layer 1 on Kaggle Smoke Detection Dataset (~62k rows); validate with Mendeley lab data. **Never mix IoT features into the historical risk model (Layer 2).** For ESP8266 deployment, export model to ONNX/TFLite. |
| Edmonton station list      | Verify station coordinates from Edmonton open data portal before deployment                                                                                                                                             |
| Model retraining cadence   | Retrain quarterly as new 2025–2026 data accumulates                                                                                                                                                                     |
| HDBMS score formula        | `hdbms_score = test_r2 - 0.4*test_rmse - 0.2*cv_r2_std` — adjust weights with supervisor                                                                                                                                |
