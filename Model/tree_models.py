from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier
from .base_model import FireRiskModel


# ──────────────────────────────────────────────
# Classification models (Fold A — IoT Detection)
# ──────────────────────────────────────────────

class RandomForestModel(FireRiskModel):
    """Random Forest Classifier — used in Fold A HDBMS pool."""

    def __init__(self, n_estimators=200, max_depth=12, min_samples_leaf=5, class_weight="balanced"):
        super().__init__("RandomForest", task="classification")
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            class_weight=class_weight,
            n_jobs=-1,
            random_state=42,
        )

    def train(self, X_train, y_train):
        self.model.fit(X_train, y_train)

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)


class DecisionTreeModel(FireRiskModel):
    def __init__(self, max_depth=None):
        super().__init__("DecisionTree", task="classification")
        self.model = DecisionTreeClassifier(max_depth=max_depth, random_state=42)

    def train(self, X_train, y_train):
        self.model.fit(X_train, y_train)

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)


# ──────────────────────────────────────────────────
# Regression models (Fold B — Civil Defense Risk)
# ──────────────────────────────────────────────────

class RandomForestRegressorModel(FireRiskModel):
    """Random Forest Regressor — used in Fold B HDBMS pool."""

    def __init__(self, n_estimators=200, max_depth=15, min_samples_leaf=5):
        super().__init__("RandomForest_Regressor", task="regression")
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            n_jobs=-1,
            random_state=42,
        )

    def train(self, X_train, y_train):
        self.model.fit(X_train, y_train)

    def predict(self, X):
        return self.model.predict(X)
