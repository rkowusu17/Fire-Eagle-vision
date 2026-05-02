import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from .base_model import FireRiskModel


class MLPNet(nn.Module):
    """PyTorch MLP backbone — supports variable output dimensions."""

    def __init__(self, input_dim, hidden_dim=64, output_dim=3):
        super(MLPNet, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.fc3 = nn.Linear(hidden_dim // 2, output_dim)

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x


class NeuralNetworkModel(FireRiskModel):
    """
    PyTorch Neural Network — classification only (Fold A IoT detection).
    For Fold B regression, use MLPRegressorModel from linear_stat_models.py instead.
    """

    def __init__(self, input_dim=None, hidden_dim=64, output_dim=2, epochs=50, lr=0.001):
        super().__init__("NeuralNetwork", task="classification")
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.epochs = epochs
        self.lr = lr
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None

    def train(self, X_train, y_train):
        if hasattr(X_train, "values"):
            X_train = X_train.values
        if hasattr(y_train, "values"):
            y_train = y_train.values

        if self.input_dim is None:
            self.input_dim = X_train.shape[1]

        self.model = MLPNet(self.input_dim, self.hidden_dim, self.output_dim).to(self.device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=self.lr)

        X_tensor = torch.FloatTensor(X_train).to(self.device)
        y_tensor = torch.LongTensor(y_train).to(self.device)

        self.model.train()
        for epoch in range(self.epochs):
            optimizer.zero_grad()
            outputs = self.model(X_tensor)
            loss = criterion(outputs, y_tensor)
            loss.backward()
            optimizer.step()

    def predict(self, X):
        if hasattr(X, "values"):
            X = X.values
        self.model.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X).to(self.device)
            outputs = self.model(X_tensor)
            _, predicted = torch.max(outputs.data, 1)
            return predicted.cpu().numpy()

    def predict_proba(self, X):
        if hasattr(X, "values"):
            X = X.values
        self.model.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X).to(self.device)
            outputs = self.model(X_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            return probabilities.cpu().numpy()
