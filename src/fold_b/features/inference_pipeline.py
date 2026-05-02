"""
Fold B Inference Pipeline — Production Preprocessor & Predictor

This module applies the same Phase B3 transformations used during training
to raw incoming incident data, enabling real-time risk scoring.

NOTE: neighbourhood_encoded has been REMOVED (it was a target-proxy).
      Historical features (fire_recurrence_rate, mean_event_duration_nbhd)
      are loaded from pre-computed training-period aggregates.
"""
import os
import joblib
import pandas as pd
import numpy as np

import sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from Model.utils import (
    engineer_temporal_features,
    engineer_geospatial_features,
    engineer_equipment_features,
    FEATURE_COLUMNS
)


class FoldBPreprocessor:
    """
    Applies all Phase B3 feature transformations for inference.
    Loads pre-computed neighbourhood statistics from the training period
    to avoid any data leakage at inference time.
    """

    def __init__(self, models_dir="outputs/models"):
        self.models_dir = models_dir

        # Load neighbourhood-level historical stats (computed from training period)
        try:
            self.nbhd_stats = pd.read_csv("data/processed/neighbourhood_risk.csv")
        except FileNotFoundError:
            self.nbhd_stats = None

        # Load neighbourhood risk map for recurrence/duration lookups
        try:
            self.nbhd_risk_map = pd.read_csv("data/processed/neighbourhood_risk_map.csv")
        except FileNotFoundError:
            self.nbhd_risk_map = None

    def preprocess(self, raw_data: pd.DataFrame) -> pd.DataFrame:
        """
        Applies all Phase B3 transformations for inference.
        raw_data should be a DataFrame representing one or more incoming incidents.
        """
        df = raw_data.copy()

        # 1. Temporal features (cyclical encoding, binary flags)
        if 'dispatch_datetime' in df.columns:
            df = engineer_temporal_features(df)

        # 2. Geospatial features (city centre distance, peripheral flag)
        df = engineer_geospatial_features(df)

        # 3. Equipment features (unit counts, has_ladder/rescue/pumper)
        if 'equipment_assigned' in df.columns:
            df = engineer_equipment_features(df)

        # 4. Categorical encoding
        severity = {
            "ST": 5, "A": 5, "B": 4, "C": 4, "E": 4, "D": 3,
            "AL": 2, "NF": 2, "SR": 1, "DG": 1, "TT": 1,
            "OT": 0, "DR": 0, "IV": 0, "BO": 0, "ME": 0,
        }
        if "response_code" in df.columns:
            df["response_code_severity"] = df["response_code"].map(severity).fillna(0)

        # 5. Historical neighbourhood stats (from training-period lookups)
        #    These are joined by neighbourhood_name from pre-computed CSVs
        if self.nbhd_stats is not None and "neighbourhood_name" in df.columns:
            stats_cols = [c for c in ['prob_fire_occurrence', 'prob_late_response']
                          if c in self.nbhd_stats.columns]
            if stats_cols:
                merge_cols = ['neighbourhood_name'] + stats_cols
                available_merge = [c for c in merge_cols if c in self.nbhd_stats.columns]
                df = df.merge(
                    self.nbhd_stats[available_merge].drop_duplicates(),
                    on='neighbourhood_name', how='left', suffixes=('', '_lookup')
                )
                # Use lookup values where original is missing
                for col in stats_cols:
                    lookup_col = f"{col}_lookup"
                    if lookup_col in df.columns:
                        df[col] = df[col].fillna(df[lookup_col])
                        df.drop(columns=[lookup_col], inplace=True)

        # 6. OHE for event_type_group
        if "event_type_group" in df.columns:
            for etype in ["FR", "OF", "VF"]:
                df[f"event_type_{etype}"] = (df["event_type_group"] == etype).astype(int)

        # 7. Fill missing columns with 0 to match FEATURE_COLUMNS
        for col in FEATURE_COLUMNS:
            if col not in df.columns:
                df[col] = 0

        return df[FEATURE_COLUMNS]


class FireRiskPredictor:
    """
    End-to-end predictor: raw incident dict -> risk score.
    """

    def __init__(self, models_dir="outputs/models"):
        self.preprocessor = FoldBPreprocessor(models_dir)
        self.model = joblib.load(f"{models_dir}/PRODUCTION_response_model.pkl")

    def predict(self, raw_data: pd.DataFrame) -> np.ndarray:
        X = self.preprocessor.preprocess(raw_data)
        return self.model.predict(X)
