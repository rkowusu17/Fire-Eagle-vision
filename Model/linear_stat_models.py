from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPRegressor
from .base_model import FireRiskModel


# ──────────────────────────────────────────────
# Classification models (Fold A — IoT Detection)
# ──────────────────────────────────────────────

class SVMModel(FireRiskModel):
    def __init__(self, kernel="rbf", probability=True):
        super().__init__("SVM", task="classification")
        self.model = SVC(kernel=kernel, probability=probability, random_state=42)

    def train(self, X_train, y_train):
        self.model.fit(X_train, y_train)

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)


class LogisticRegressionModel(FireRiskModel):
    def __init__(self):
        super().__init__("LogisticRegression", task="classification")
        self.model = LogisticRegression(max_iter=500, random_state=42)

    def train(self, X_train, y_train):
        self.model.fit(X_train, y_train)

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)


class NaiveBayesModel(FireRiskModel):
    def __init__(self):
        super().__init__("GaussianNB", task="classification")
        self.model = GaussianNB()

    def train(self, X_train, y_train):
        self.model.fit(X_train, y_train)

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)


# ──────────────────────────────────────────────────
# Regression models (Fold B — Civil Defense Risk)
# ──────────────────────────────────────────────────

class LinearRegressionModel(FireRiskModel):
    """Linear Regression — Fold B HDBMS baseline."""

    def __init__(self):
        super().__init__("LinearRegression", task="regression")
        self.model = LinearRegression()

    def train(self, X_train, y_train):
        self.model.fit(X_train, y_train)

    def predict(self, X):
        return self.model.predict(X)


class RidgeRegressionModel(FireRiskModel):
    """Ridge Regression — Fold B HDBMS candidate."""

    def __init__(self, alpha=1.0):
        super().__init__("Ridge", task="regression")
        self.model = Ridge(alpha=alpha)

    def train(self, X_train, y_train):
        self.model.fit(X_train, y_train)

    def predict(self, X):
        return self.model.predict(X)


class MLPRegressorModel(FireRiskModel):
    """Scikit-learn MLP Regressor — Fold B HDBMS candidate."""

    def __init__(self, hidden_layer_sizes=(128, 64, 32), max_iter=500):
        super().__init__("MLP_Regressor", task="regression")
        self.model = MLPRegressor(
            hidden_layer_sizes=hidden_layer_sizes,
            activation="relu",
            max_iter=max_iter,
            early_stopping=True,
            random_state=42,
        )

    def train(self, X_train, y_train):
        self.model.fit(X_train, y_train)

    def predict(self, X):
        return self.model.predict(X)
