import xgboost as xgb
import lightgbm as lgb
from .base_model import FireRiskModel


# ──────────────────────────────────────────────
# Classification models (Fold A — IoT Detection)
# ──────────────────────────────────────────────

class XGBoostModel(FireRiskModel):
    """XGBoost Classifier — Fold A candidate."""

    def __init__(self, n_estimators=200, max_depth=6, learning_rate=0.05,
                 scale_pos_weight=1.0):
        super().__init__("XGBoost", task="classification")
        self.model = xgb.XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        )

    def train(self, X_train, y_train):
        if hasattr(X_train, "values"):
            X_train = X_train.values
        if hasattr(y_train, "values"):
            y_train = y_train.values
        self.model.fit(X_train, y_train)

    def predict(self, X):
        if hasattr(X, "values"):
            X = X.values
        return self.model.predict(X)

    def predict_proba(self, X):
        if hasattr(X, "values"):
            X = X.values
        return self.model.predict_proba(X)


class LightGBMModel(FireRiskModel):
    """LightGBM Classifier — Fold A candidate."""

    def __init__(self, n_estimators=200, max_depth=8, learning_rate=0.05,
                 is_unbalance=True):
        super().__init__("LightGBM", task="classification")
        self.model = lgb.LGBMClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            is_unbalance=is_unbalance,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )

    def train(self, X_train, y_train):
        if hasattr(X_train, "values"):
            X_train = X_train.values
        if hasattr(y_train, "values"):
            y_train = y_train.values
        self.model.fit(X_train, y_train)

    def predict(self, X):
        if hasattr(X, "values"):
            X = X.values
        return self.model.predict(X)

    def predict_proba(self, X):
        if hasattr(X, "values"):
            X = X.values
        return self.model.predict_proba(X)


# ──────────────────────────────────────────────────
# Regression models (Fold B — Civil Defense Risk)
# ──────────────────────────────────────────────────

class XGBoostRegressorModel(FireRiskModel):
    """XGBoost Regressor — Fold B HDBMS candidate."""

    def __init__(self, n_estimators=300, max_depth=8, learning_rate=0.05,
                 subsample=0.8, colsample_bytree=0.8):
        super().__init__("XGBoost_Regressor", task="regression")
        self.model = xgb.XGBRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            random_state=42,
            n_jobs=-1,
        )

    def train(self, X_train, y_train):
        if hasattr(X_train, "values"):
            X_train = X_train.values
        if hasattr(y_train, "values"):
            y_train = y_train.values
        self.model.fit(X_train, y_train)

    def predict(self, X):
        if hasattr(X, "values"):
            X = X.values
        return self.model.predict(X)


class LightGBMRegressorModel(FireRiskModel):
    """LightGBM Regressor — Fold B HDBMS candidate."""

    def __init__(self, n_estimators=300, max_depth=8, learning_rate=0.05,
                 subsample=0.8):
        super().__init__("LightGBM_Regressor", task="regression")
        self.model = lgb.LGBMRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )

    def train(self, X_train, y_train):
        if hasattr(X_train, "values"):
            X_train = X_train.values
        if hasattr(y_train, "values"):
            y_train = y_train.values
        self.model.fit(X_train, y_train)

    def predict(self, X):
        if hasattr(X, "values"):
            X = X.values
        return self.model.predict(X)
