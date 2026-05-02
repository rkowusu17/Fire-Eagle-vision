import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    mean_absolute_error, mean_squared_error, r2_score,
    precision_recall_curve, classification_report,
)
from sklearn.model_selection import cross_val_score, TimeSeriesSplit

# ── Fold A (IoT Classification) models ──
from .tree_models import RandomForestModel, DecisionTreeModel
from .linear_stat_models import SVMModel, LogisticRegressionModel, NaiveBayesModel
from .boosting_models import XGBoostModel, LightGBMModel
from .neural_network import NeuralNetworkModel

# ── Fold B (Civil Defense Regression) models ──
from .tree_models import RandomForestRegressorModel
from .linear_stat_models import LinearRegressionModel, RidgeRegressionModel, MLPRegressorModel
from .boosting_models import XGBoostRegressorModel, LightGBMRegressorModel


class HDBMS:
    """
    Hybrid Dynamic Best Model Selection (Two-Fold Architecture)

    Supports two modes:
      - Fold A (classification): Selects best IoT fire detection classifier
        using AUC + F1 composite score.
      - Fold B (regression): Selects best historical risk regressor
        using R² - 0.4*RMSE - 0.2*CV_std composite score.
    """

    def __init__(self, fold="A", input_dim=None):
        """
        Args:
            fold: 'A' for IoT classification, 'B' for civil defense regression.
            input_dim: Required only if using NeuralNetworkModel in Fold A.
        """
        self.fold = fold.upper()
        self.best_model = None
        self.performance_history = {}
        self.results = []

        if self.fold == "A":
            self.models = [
                LogisticRegressionModel(),
                RandomForestModel(),
                XGBoostModel(),
                LightGBMModel(),
                NeuralNetworkModel(input_dim=input_dim),
            ]
        elif self.fold == "B":
            self.models = [
                LinearRegressionModel(),
                RidgeRegressionModel(),
                RandomForestRegressorModel(),
                XGBoostRegressorModel(),
                LightGBMRegressorModel(),
                MLPRegressorModel(),
            ]
        else:
            raise ValueError(f"Invalid fold: '{fold}'. Must be 'A' or 'B'.")

    # ──────────────────────────────────────────────
    # Fold A — IoT Classification Selection
    # ──────────────────────────────────────────────

    def fit_and_select_fold_a(self, X_train, y_train, X_test, y_test):
        """
        Train all Fold A classifiers. Select by highest AUC.
        Returns the best model object.
        """
        if self.fold != "A":
            raise RuntimeError("fit_and_select_fold_a requires fold='A'.")

        best_score = -1
        self.results = []

        for model in self.models:
            name = model.model_name
            print(f"  Training {name}...")
            try:
                model.train(X_train, y_train)
                y_pred = model.predict(X_test)
                y_prob = model.predict_proba(X_test)[:, 1]

                auc = roc_auc_score(y_test, y_prob)
                f1 = f1_score(y_test, y_pred)
                acc = accuracy_score(y_test, y_pred)

                result = {
                    "model_name": name,
                    "model_object": model,
                    "auc": auc,
                    "f1": f1,
                    "accuracy": acc,
                }
                self.results.append(result)
                self.performance_history[name] = {
                    "auc": auc, "f1": f1, "accuracy": acc
                }

                print(f"    AUC: {auc:.4f} | F1: {f1:.4f} | Acc: {acc:.4f}")

                if auc > best_score:
                    best_score = auc
                    self.best_model = model

            except Exception as e:
                print(f"    [FAILED] Failed: {e}")

        print(f"\n[BEST] Fold A Best: {self.best_model.model_name} (AUC: {best_score:.4f})")
        return self.best_model

    # ──────────────────────────────────────────────────
    # Fold B — Civil Defense Regression Selection
    # ──────────────────────────────────────────────────

    def fit_and_select_fold_b(self, X_train, y_train, X_test, y_test, cv=None):
        """
        Train all Fold B regressors. Select by HDBMS composite score:
            hdbms_score = test_r2 - 0.4 * test_rmse - 0.2 * cv_r2_std

        Args:
            cv: Cross-validation splitter (default: TimeSeriesSplit(n_splits=10)).
        """
        if self.fold != "B":
            raise RuntimeError("fit_and_select_fold_b requires fold='B'.")

        if cv is None:
            cv = TimeSeriesSplit(n_splits=10)

        best_score = -np.inf
        self.results = []

        for model in self.models:
            name = model.model_name
            print(f"  Training {name}...")
            try:
                # Cross-validation on training set
                cv_r2 = cross_val_score(
                    model.model, X_train, y_train, cv=cv, scoring="r2", n_jobs=-1
                )
                cv_mae = -cross_val_score(
                    model.model, X_train, y_train, cv=cv,
                    scoring="neg_mean_absolute_error", n_jobs=-1
                )
                cv_rmse = np.sqrt(-cross_val_score(
                    model.model, X_train, y_train, cv=cv,
                    scoring="neg_mean_squared_error", n_jobs=-1
                ))

                # Final fit on full training set
                model.train(X_train, y_train)
                y_pred = model.predict(X_test)

                test_mae = mean_absolute_error(y_test, y_pred)
                test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
                test_r2 = r2_score(y_test, y_pred)

                # HDBMS composite score (from plan)
                hdbms_score = test_r2 - 0.4 * test_rmse - 0.2 * cv_r2.std()

                result = {
                    "model_name": name,
                    "model_object": model,
                    "cv_r2_mean": cv_r2.mean(),
                    "cv_r2_std": cv_r2.std(),
                    "cv_mae_mean": cv_mae.mean(),
                    "cv_rmse_mean": cv_rmse.mean(),
                    "test_mae": test_mae,
                    "test_rmse": test_rmse,
                    "test_r2": test_r2,
                    "hdbms_score": hdbms_score,
                }
                self.results.append(result)
                self.performance_history[name] = {
                    k: v for k, v in result.items() if k != "model_object"
                }

                print(f"    R²: {test_r2:.4f} | MAE: {test_mae:.4f} | "
                      f"RMSE: {test_rmse:.4f} | HDBMS: {hdbms_score:.4f}")

                if hdbms_score > best_score:
                    best_score = hdbms_score
                    self.best_model = model

            except Exception as e:
                print(f"    ✗ Failed: {e}")

        print(f"\n✅ Fold B Best: {self.best_model.model_name} "
              f"(HDBMS Score: {best_score:.4f})")
        return self.best_model

    # ──────────────────────────────────────────────
    # Unified interface
    # ──────────────────────────────────────────────

    def fit_and_select(self, X_train, y_train, X_test, y_test, cv=None):
        """Convenience dispatcher — calls the correct fold method."""
        if self.fold == "A":
            return self.fit_and_select_fold_a(X_train, y_train, X_test, y_test)
        else:
            return self.fit_and_select_fold_b(X_train, y_train, X_test, y_test, cv=cv)

    def predict(self, X):
        if self.best_model is None:
            raise RuntimeError("No model selected. Run fit_and_select first.")
        return self.best_model.predict(X)

    def predict_proba(self, X):
        if self.best_model is None:
            raise RuntimeError("No model selected. Run fit_and_select first.")
        return self.best_model.predict_proba(X)

    def get_results_dataframe(self):
        """Return a sorted DataFrame of all model results."""
        if not self.results:
            return pd.DataFrame()

        df = pd.DataFrame([
            {k: v for k, v in r.items() if k != "model_object"}
            for r in self.results
        ])

        if self.fold == "A":
            return df.sort_values("auc", ascending=False).reset_index(drop=True)
        else:
            return df.sort_values("hdbms_score", ascending=False).reset_index(drop=True)

    def get_risk_level(self, score, low_thresh=3.33, high_thresh=6.66):
        """
        Map a risk score (0–10) to a risk level.
        Thresholds should be calibrated from data (Phase B6).
        """
        if score <= low_thresh:
            return "Low"
        elif score <= high_thresh:
            return "Medium"
        else:
            return "High"

    def calibrate_iot_threshold(self, X_test, y_test, target_recall=0.95):
        """
        Find the probability threshold where recall >= target_recall.
        Only applicable in Fold A.
        Returns (threshold, precision_at_threshold, recall_at_threshold).
        """
        if self.fold != "A":
            raise RuntimeError("calibrate_iot_threshold is only for Fold A.")
        if self.best_model is None:
            raise RuntimeError("No model selected. Run fit_and_select first.")

        y_prob = self.best_model.predict_proba(X_test)[:, 1]
        precision, recall, thresholds = precision_recall_curve(y_test, y_prob)
        
        # thresholds is 1 element shorter than precision/recall
        # thresholds[i] corresponds to precision[i] and recall[i]
        high_recall_mask = recall[:-1] >= target_recall
        
        if not high_recall_mask.any():
            print(f"⚠️ Cannot achieve recall >= {target_recall}. "
                  f"Max recall: {recall.max():.3f}")
            return None, None, None

        # Find best precision among those that meet the recall target
        best_idx = np.argmax(precision[:-1][high_recall_mask])
        threshold = thresholds[high_recall_mask][best_idx]
        p = precision[:-1][high_recall_mask][best_idx]
        r = recall[:-1][high_recall_mask][best_idx]

        print(f"Calibrated threshold: {threshold:.3f} "
              f"(Precision: {p:.3f}, Recall: {r:.3f})")
        return threshold, p, r
