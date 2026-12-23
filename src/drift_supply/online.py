"""Parameter-light online correction head used after forecast residuals arrive."""
from __future__ import annotations

import numpy as np


class NodeAffineAdapter:
    """Per-node affine calibrator: adapted = scale * base_prediction + bias.

    It updates only after the ground-truth value becomes available. This ensures
    the current prediction is made before seeing its target. The base GNN remains
    frozen in this starter implementation; adapting a neural head is a planned
    extension after the baseline pipeline is validated.
    """
    def __init__(self, num_nodes: int, learning_rate: float = 0.015,
                 min_scale: float = 0.5, max_scale: float = 1.5, max_abs_bias: float = 2.5):
        if num_nodes < 1:
            raise ValueError("num_nodes must be positive")
        self.scale = np.ones(num_nodes, dtype=np.float32)
        self.bias = np.zeros(num_nodes, dtype=np.float32)
        self.learning_rate = float(learning_rate)
        self.min_scale = float(min_scale)
        self.max_scale = float(max_scale)
        self.max_abs_bias = float(max_abs_bias)
        self.update_count = 0

    def predict(self, base_prediction: np.ndarray) -> np.ndarray:
        base_prediction = np.asarray(base_prediction, dtype=np.float32)
        return self.scale * base_prediction + self.bias

    def update(self, base_prediction: np.ndarray, target: np.ndarray) -> None:
        """One gradient step on squared error after target disclosure."""
        base_prediction = np.asarray(base_prediction, dtype=np.float32)
        target = np.asarray(target, dtype=np.float32)
        if base_prediction.shape != self.scale.shape or target.shape != self.scale.shape:
            raise ValueError("Prediction/target shape does not match adapter node count.")
        prediction = self.predict(base_prediction)
        error = prediction - target
        # Independent node-wise gradients for the two scalar parameters per node.
        self.scale -= self.learning_rate * 2.0 * error * base_prediction
        self.bias -= self.learning_rate * 2.0 * error
        np.clip(self.scale, self.min_scale, self.max_scale, out=self.scale)
        np.clip(self.bias, -self.max_abs_bias, self.max_abs_bias, out=self.bias)
        self.update_count += 1

    def parameter_count(self) -> int:
        return int(self.scale.size + self.bias.size)
