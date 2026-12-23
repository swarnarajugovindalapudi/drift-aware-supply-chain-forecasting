"""Residual-based concept-drift monitoring (CUSUM-style)."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class CUSUMDriftDetector:
    """One-sided CUSUM detector over per-timestep model error.

    The calibration mean/std must be estimated from a chronologically earlier
    validation period. This detector is a practical baseline, not a statistical
    guarantee under autocorrelated residuals.
    """
    baseline_mean: float
    baseline_std: float
    threshold_sigma: float = 4.0
    allowance_fraction: float = 1.0
    accumulator: float = 0.0
    alarmed: bool = False
    alarms: int = 0

    @classmethod
    def fit(cls, validation_errors: np.ndarray, threshold_sigma: float = 4.0, allowance_fraction: float = 1.0):
        errors = np.asarray(validation_errors, dtype=float).reshape(-1)
        errors = errors[np.isfinite(errors)]
        if len(errors) < 5:
            raise ValueError("At least five finite validation errors are required to calibrate drift detection.")
        std = float(np.std(errors, ddof=1))
        if std < 1e-8:
            std = 1e-3
        return cls(float(np.mean(errors)), std, threshold_sigma, allowance_fraction)

    @property
    def threshold(self) -> float:
        return max(1e-3, self.threshold_sigma * self.baseline_std)

    @property
    def allowance(self) -> float:
        return self.allowance_fraction * self.baseline_std

    def update(self, error: float) -> bool:
        if not np.isfinite(error):
            return False
        increment = float(error) - self.baseline_mean - self.allowance
        self.accumulator = max(0.0, self.accumulator + increment)
        new_alarm = self.accumulator > self.threshold
        if new_alarm and not self.alarmed:
            self.alarms += 1
        self.alarmed = self.alarmed or new_alarm
        return self.alarmed

    def reset(self) -> None:
        self.accumulator = 0.0
        self.alarmed = False
