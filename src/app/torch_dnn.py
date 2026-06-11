"""PyTorch DNN helpers for notebook-exported artifacts."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn


class BankDNN(nn.Module):
    """Small binary classifier matching the notebook DNN architecture."""

    def __init__(self, input_size: int, hidden_1: int, hidden_2: int, output_size: int = 1) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, hidden_1),
            nn.ReLU(),
            nn.Linear(hidden_1, hidden_2),
            nn.ReLU(),
            nn.Linear(hidden_2, output_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return logits; sigmoid is applied only during prediction."""
        return self.layers(x)


def build_torch_dnn(artifact: Mapping[str, Any]) -> BankDNN:
    """Rebuild the DNN stored in a joblib artifact."""
    architecture = artifact.get("architecture")
    if not isinstance(architecture, Mapping):
        raise ValueError("Invalid torch_dnn artifact: missing architecture mapping.")

    feature_columns = artifact.get("feature_columns", [])
    input_layer = int(architecture.get("input_layer") or len(feature_columns))
    hidden_layer_1 = int(architecture["hidden_layer_1"])
    hidden_layer_2 = int(architecture["hidden_layer_2"])
    output_layer = int(architecture.get("output_layer", 1))

    model = BankDNN(input_layer, hidden_layer_1, hidden_layer_2, output_layer)
    state_dict = artifact.get("state_dict")
    if not isinstance(state_dict, Mapping):
        raise ValueError("Invalid torch_dnn artifact: missing state_dict mapping.")

    model.load_state_dict(dict(state_dict))
    model.eval()
    return model


def predict_torch_dnn_positive_probability(
    model: BankDNN,
    scaler: Any,
    aligned_feature_frame: pd.DataFrame,
) -> np.ndarray:
    """Scale aligned features and return positive-class probabilities."""
    if scaler is None or not hasattr(scaler, "transform"):
        raise ValueError("Invalid torch_dnn artifact: scaler with transform() is required.")

    scaled_features = scaler.transform(aligned_feature_frame)
    feature_tensor = torch.tensor(np.asarray(scaled_features), dtype=torch.float32)
    with torch.no_grad():
        logits = model(feature_tensor)
        probabilities = torch.sigmoid(logits).cpu().numpy().ravel()
    return probabilities
