import os
import sys
import joblib
import pandas as pd
import numpy as np

# Add project root to path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.fold_b.features.inference_pipeline import FoldBPreprocessor
from src.convergence.risk_fusion import fuse_risk, get_risk_status

import json

class RapidResponseEngine:
    """
    Master Inference Engine for Rapid Response.
    Fuses Fold A (IoT) and Fold B (Historical) models.
    """
    def __init__(self, models_dir="outputs/models"):
        self.models_dir = models_dir
        
        # Load Fold A (IoT)
        print("Loading Fold A (IoT Real-Time) Model...")
        self.iot_model = joblib.load(f"{models_dir}/PRODUCTION_iot_fire_model.pkl")
        
        # Load IoT metadata from JSON
        meta_path = f"{models_dir}/iot_model_metadata.json"
        if os.path.exists(meta_path):
            with open(meta_path, 'r') as f:
                self.iot_metadata = json.load(f)
        else:
            self.iot_metadata = {}
        self.iot_features = self.iot_metadata.get('features', ["Temperature[C]", "Humidity[%]", "TVOC[ppb]", "eCO2[ppm]", "Raw H2", "Raw Ethanol", "Pressure[hPa]", "PM1.0", "PM2.5"])
        self.iot_threshold = self.iot_metadata.get('threshold', 0.5)

        # Load Fold B (Historical)
        print("Loading Fold B (Civil Defense Historical) Model...")
        self.hist_preprocessor = FoldBPreprocessor(models_dir)
        self.hist_model = joblib.load(f"{models_dir}/PRODUCTION_response_model.pkl")

    def run_inference(self, iot_telemetry: dict, incident_context: dict):
        """
        Runs the full convergence pipeline.
        
        iot_telemetry: dict with MQ-2, DHT11 readings.
        incident_context: dict with neighbourhood_name, coordinates, etc.
        """
        # 1. Fold A: Real-Time IoT Probability
        iot_df = pd.DataFrame([iot_telemetry])
        # Ensure all features present
        for f in self.iot_features:
            if f not in iot_df.columns: iot_df[f] = 0
            
        iot_prob = float(self.iot_model.predict_proba(iot_df[self.iot_features])[0, 1])
        
        # 2. Fold B: Historical Civil Defense Risk
        hist_df = pd.DataFrame([incident_context])
        hist_processed = self.hist_preprocessor.preprocess(hist_df)
        hist_score = float(self.hist_model.predict(hist_processed)[0])
        hist_score = np.clip(hist_score, 0, 10) # Bounded 0-10
        
        # 3. Convergence: Risk Fusion
        # w_sensor=0.35, w_history=0.65 as discussed in architecture
        final_risk_prob = fuse_risk(iot_prob, hist_score)
        risk_status = get_risk_status(final_risk_prob)
        
        # 4. Response Logic
        alert_triggered = False
        if risk_status == 'High' or iot_prob >= self.iot_threshold:
            alert_triggered = True
            self.trigger_alert(iot_prob, risk_status)

        return {
            "iot_probability": round(iot_prob, 4),
            "historical_risk_score": round(hist_score, 2),
            "fused_risk_probability": round(final_risk_prob, 4),
            "risk_status": risk_status,
            "alert_triggered": alert_triggered
        }

    def trigger_alert(self, iot_prob, risk_status):
        """Trigger physical hardware (ESP8266 relay) and cloud logging."""
        print(f"\n[ALERT] FIRE RISK DETECTED!")
        print(f"   - Status: {risk_status}")
        print(f"   - IoT Probability: {iot_prob:.2f}")
        print(f"   - Action: Activating ESP8266 Relay Module...")
        # In production: requests.post("http://esp8266-ip/alert", data={"status": "ON"})

if __name__ == "__main__":
    # DEMONSTRATION
    engine = RapidResponseEngine()
    
    # Mock Data: Normal Conditions in Downtown
    print("\n--- Testing Normal Scenario ---")
    normal_iot = {"UTC": 1654733331, "Temperature[C]": 22.5, "Humidity[%]": 45.0, "TVOC[ppb]": 50, "eCO2[ppm]": 400, "Raw H2": 12000, "Raw Ethanol": 18000, "Pressure[hPa]": 939.0, "PM1.0": 0.5, "PM2.5": 0.8, "NC0.5": 3.0, "NC1.0": 0.5, "NC2.5": 0.0, "CNT": 100}
    normal_context = {"neighbourhood_name": "Downtown", "latitude": 53.546, "longitude": -113.493, "dispatch_datetime": "2026-05-01 12:00:00", "response_code": "OT", "event_type_group": "Medical"}
    
    res1 = engine.run_inference(normal_iot, normal_context)
    print(res1)
    
    # Mock Data: Smoke Detected in a high-risk area
    print("\n--- Testing High Risk Scenario ---")
    fire_iot = {"UTC": 1654736513.0, "Temperature[C]": 9.331, "Humidity[%]": 63.11, "TVOC[ppb]": 0.0, "eCO2[ppm]": 400.0, "Raw H2": 13457.0, "Raw Ethanol": 20348.0, "Pressure[hPa]": 939.193, "PM1.0": 2.07, "PM2.5": 2.15, "NC0.5": 14.24, "NC1.0": 2.22, "NC2.5": 0.05, "CNT": 3182.0}
    fire_context = {"neighbourhood_name": "Edmonton South Central East", "latitude": 53.535, "longitude": -113.485, "dispatch_datetime": "2026-07-15 14:00:00", "response_code": "A", "event_type_group": "Fire"}
    
    res2 = engine.run_inference(fire_iot, fire_context)
    print(res2)
