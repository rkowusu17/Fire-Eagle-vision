# 🚀 Rapid Response: Running the Two-Fold Architecture

The project has been successfully restructured into the **Two-Fold Parallel Pipeline** outlined in the master plan. The existing `Model` folder and Jupyter Notebook have been updated to reflect exactly this plan.

## 1. What Has Changed
1. **Model Folder completely rewritten** 
    - Separated models carefully into Classification (`Fold A: IoT`) and Regression (`Fold B: Historical`).
    - Extended the `HDBMS` selection engine to cleanly handle both task types, including Cross-Validation logic and calibration loops explicitly requested by the markdown phase plan.
    - Added the `utils.py` completely aligning with geospatial calculations, Haversine checks for station proximity, equipment parsing, temporal cycling encodings, etc.
2. **Notebook fully implemented** mapped line-to-line with the Phase Plans for easy reproducibility.

---

## 2. Setting Up the Environment

The `requirements.txt` has been updated with the missing geospatial and machine learning libraries (`geopandas`, `shap`, `imbalanced-learn`, `numba`, etc.). They have already been installed into the environment `rapid_env`!

To activate the environment in the future:
```powershell
# Windows
.\rapid_env\Scripts\activate
```

---

## 3. Data Download Checklist

Before hitting "Run All" in the Jupyter notebook, ensure you place the following files inside your `data/` folder:

### 🅰️ Fold A (IoT)
You need the **Kaggle Smoke Detection Dataset** (~62k rows).
1. Download it from [Kaggle](https://www.kaggle.com/datasets/deepcontractor/smoke-detection-dataset) or the [GitHub mirror](https://github.com/dakShh/smoke-detection-dataset).
2. Save it as: `data/smoke_detection_iot.csv`

### 🅱️ Fold B (Historical Civil Defense)
Keep the primary Historical fire events loaded inside `data/Fire_Response_Current_and_Historical_20260421.csv`.

---

## 4. Running the Pipeline

Open `load_preprocess.ipynb` inside Jupyter Lab/Notebook and run all cells.
The notebook will execute the architectural plan step-by-step:
1. Load **Fold A**, train & auto-select the best classification algorithm via `HDBMS`, find the optimal threshold for >=95% recall, and save it to `outputs/models/PRODUCTION_iot_fire_model.pkl`.
2. Load **Fold B**, compute Service Proximity metrics, calculate probabilities, extract NLP rules from `equipment_assigned`, time-bound data 2011-2023, run `HDBMS` search via Cross-Validation, and save it to `outputs/models/PRODUCTION_response_model.pkl`.

You will see outputs appearing directly in:
`outputs/models/` — Storing model artifacts and `model_metadata.json` files.
`outputs/reports/` — Storing evaluation CSV score tables.
`data/processed/` & `data/features/` — Storing Parquet pipeline caches avoiding recalculations.
