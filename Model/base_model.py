from abc import ABC, abstractmethod
import joblib
import os


class FireRiskModel(ABC):
    """
    Base class for all fire risk prediction models.
    Supports both classification (Fold A) and regression (Fold B) tasks
    via a unified interface.
    """

    def __init__(self, model_name, task="classification"):
        """
        Args:
            model_name: Human-readable name for the model.
            task: Either 'classification' or 'regression'.
        """
        self.model_name = model_name
        self.task = task
        self.model = None

    @abstractmethod
    def train(self, X_train, y_train):
        pass

    @abstractmethod
    def predict(self, X):
        pass

    def predict_proba(self, X):
        """Return class probabilities. Only applicable for classification."""
        if self.task != "classification":
            raise NotImplementedError(
                f"{self.model_name} is a regression model and does not support predict_proba."
            )
        raise NotImplementedError("Subclass must implement predict_proba for classification.")

    def save(self, path):
        if self.model:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            joblib.dump(self.model, path)
            print(f"Model saved to {path}")
        else:
            print("No model to save. Train the model first.")

    def load(self, path):
        if os.path.exists(path):
            self.model = joblib.load(path)
            print(f"Model loaded from {path}")
        else:
            print(f"File {path} not found.")
