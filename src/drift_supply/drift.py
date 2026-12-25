"""Residual-based concept-drift monitoring (CUSUM, Page-Hinkley, and policy wrapper)."""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np


def _validate_detector_params(threshold_sigma: float, allowance_fraction: float) -> tuple[float, float]:
    """Validate finite, positive detector threshold and non-negative allowance."""
    th = float(threshold_sigma)
    al = float(allowance_fraction)
    if not math.isfinite(th) or th <= 0.0:
        raise ValueError(f"threshold_sigma must be finite and > 0; got {threshold_sigma}.")
    if not math.isfinite(al) or al < 0.0:
        raise ValueError(f"allowance_fraction must be finite and >= 0; got {allowance_fraction}.")
    return th, al


def _calibrate_mean_std(validation_errors: np.ndarray) -> tuple[float, float, int]:
    """Compute baseline mean/std from chronologically earlier validation errors.

    Guards against zero or near-zero variance by clamping std < 1e-8 to 1e-3.
    """
    errors = np.asarray(validation_errors, dtype=float).reshape(-1)
    errors = errors[np.isfinite(errors)]
    if len(errors) < 5:
        raise ValueError("At least five finite validation errors are required to calibrate drift detection.")
    std = float(np.std(errors, ddof=1))
    if std < 1e-8:
        std = 1e-3
    return float(np.mean(errors)), std, len(errors)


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
    last_raw_alarm: bool = False
    alarms: int = 0

    @classmethod
    def fit(cls, validation_errors: np.ndarray, threshold_sigma: float = 4.0, allowance_fraction: float = 1.0):
        th, al = _validate_detector_params(threshold_sigma, allowance_fraction)
        mean, std, _ = _calibrate_mean_std(validation_errors)
        return cls(mean, std, th, al)

    @property
    def threshold(self) -> float:
        return max(1e-3, self.threshold_sigma * self.baseline_std)

    @property
    def allowance(self) -> float:
        return self.allowance_fraction * self.baseline_std

    def update(self, error: float) -> bool:
        if not np.isfinite(error):
            self.last_raw_alarm = False
            return self.alarmed
        increment = float(error) - self.baseline_mean - self.allowance
        self.accumulator = max(0.0, self.accumulator + increment)
        new_alarm = self.accumulator > self.threshold
        self.last_raw_alarm = new_alarm
        if new_alarm and not self.alarmed:
            self.alarms += 1
        self.alarmed = self.alarmed or new_alarm
        return self.alarmed

    def reset(self) -> None:
        self.accumulator = 0.0
        self.alarmed = False
        self.last_raw_alarm = False


@dataclass
class PageHinkleyDriftDetector:
    """One-sided Page-Hinkley detector over per-timestep model error.

    Tracks the cumulative deviation of the residual stream from its running
    mean minus an allowance delta = allowance_fraction * baseline_std, and
    alarms when (U_t - min(U_1..U_t)) > threshold_sigma * baseline_std.
    Warm-started with the late validation mean and sample count so the running
    mean is stable at the start of the test period.
    """
    baseline_mean: float
    baseline_std: float
    threshold_sigma: float = 4.0
    allowance_fraction: float = 1.0
    initial_count: int = 0
    running_mean: float = 0.0
    count: int = 0
    cumulative_sum: float = 0.0
    min_cumulative_sum: float = 0.0
    alarmed: bool = False
    last_raw_alarm: bool = False
    alarms: int = 0

    def __post_init__(self) -> None:
        if self.count == 0 and self.initial_count > 0:
            self.running_mean = float(self.baseline_mean)
            self.count = int(self.initial_count)

    @classmethod
    def fit(cls, validation_errors: np.ndarray, threshold_sigma: float = 4.0, allowance_fraction: float = 1.0):
        th, al = _validate_detector_params(threshold_sigma, allowance_fraction)
        mean, std, n_obs = _calibrate_mean_std(validation_errors)
        return cls(
            baseline_mean=mean,
            baseline_std=std,
            threshold_sigma=th,
            allowance_fraction=al,
            initial_count=n_obs,
            running_mean=mean,
            count=n_obs,
        )

    @property
    def threshold(self) -> float:
        return max(1e-3, self.threshold_sigma * self.baseline_std)

    @property
    def allowance(self) -> float:
        return self.allowance_fraction * self.baseline_std

    def update(self, error: float) -> bool:
        if not np.isfinite(error):
            self.last_raw_alarm = False
            return self.alarmed
        value = float(error)
        self.count += 1
        self.running_mean += (value - self.running_mean) / self.count
        self.cumulative_sum += value - self.running_mean - self.allowance
        self.min_cumulative_sum = min(self.min_cumulative_sum, self.cumulative_sum)
        new_alarm = (self.cumulative_sum - self.min_cumulative_sum) > self.threshold
        self.last_raw_alarm = new_alarm
        if new_alarm and not self.alarmed:
            self.alarms += 1
        self.alarmed = self.alarmed or new_alarm
        return self.alarmed

    def reset(self) -> None:
        self.running_mean = float(self.baseline_mean)
        self.count = int(self.initial_count)
        self.cumulative_sum = 0.0
        self.min_cumulative_sum = 0.0
        self.alarmed = False
        self.last_raw_alarm = False


@dataclass(frozen=True)
class PolicyDecision:
    """Per-step causal decision returned by DetectorPolicy.step."""
    raw_alarm: bool
    confirmed_alarm: bool
    should_update: bool
    in_cooldown: bool


@dataclass
class DetectorPolicy:
    """Causal confirmation and cooldown wrapper around a residual drift detector.

    Parameters
    ----------
    detector:
        Underlying calibrated detector (`CUSUMDriftDetector` or `PageHinkleyDriftDetector`).
    confirm_window:
        Rolling window length over recent raw threshold crossings (>= 1).
    confirm_required:
        Number of raw threshold crossings required within `confirm_window` to
        confirm an alarm (1 <= confirm_required <= confirm_window).
    cooldown_steps:
        Number of steps after a confirmed alarm during which repeated alarms and
        repeated updates are suppressed in `"cooldown"` mode (>= 0).
    policy_mode:
        - `"latch"` (default): once confirmed, keeps adaptation active for the
          remainder of the stream (backward-compatible with v0.1/v0.2 baseline).
        - `"cooldown"`: on confirmation, emits a confirmed alarm, triggers one
          update step, resets the base detector and vote window, ignores repeated
          alarms/updates for `cooldown_steps` steps, and then resumes monitoring.

    The wrapper accepts only a scalar residual `error` at each step and never
    accesses shift locations or shift labels.
    """
    detector: CUSUMDriftDetector | PageHinkleyDriftDetector
    confirm_window: int = 1
    confirm_required: int = 1
    cooldown_steps: int = 0
    policy_mode: str = "latch"
    _recent_raw: deque[bool] = field(init=False, repr=False)
    latched_active: bool = False
    remaining_cooldown: int = 0
    confirmed_alarms: int = 0

    def __post_init__(self) -> None:
        if self.confirm_window < 1:
            raise ValueError(f"confirm_window must be >= 1; got {self.confirm_window}.")
        if not (1 <= self.confirm_required <= self.confirm_window):
            raise ValueError(
                f"confirm_required must satisfy 1 <= confirm_required <= confirm_window "
                f"({self.confirm_window}); got {self.confirm_required}."
            )
        if self.cooldown_steps < 0:
            raise ValueError(f"cooldown_steps must be >= 0; got {self.cooldown_steps}.")
        if self.policy_mode not in {"latch", "cooldown"}:
            raise ValueError(f"Unsupported policy_mode '{self.policy_mode}'. Choose 'latch' or 'cooldown'.")
        self._recent_raw = deque(maxlen=self.confirm_window)

    @property
    def baseline_mean(self) -> float:
        return self.detector.baseline_mean

    @property
    def baseline_std(self) -> float:
        return self.detector.baseline_std

    @property
    def threshold(self) -> float:
        return self.detector.threshold

    @property
    def allowance(self) -> float:
        return self.detector.allowance

    def step(self, error: float) -> PolicyDecision:
        """Process one newly revealed residual error causally."""
        if self.policy_mode == "cooldown" and self.remaining_cooldown > 0:
            self.remaining_cooldown -= 1
            return PolicyDecision(
                raw_alarm=False,
                confirmed_alarm=False,
                should_update=False,
                in_cooldown=True,
            )

        self.detector.update(error)
        raw_alarm = bool(self.detector.last_raw_alarm)

        if self.policy_mode == "latch" and self.latched_active:
            return PolicyDecision(
                raw_alarm=raw_alarm,
                confirmed_alarm=False,
                should_update=True,
                in_cooldown=False,
            )

        self._recent_raw.append(raw_alarm)
        confirmed = sum(self._recent_raw) >= self.confirm_required
        if not confirmed:
            return PolicyDecision(
                raw_alarm=raw_alarm,
                confirmed_alarm=False,
                should_update=False,
                in_cooldown=False,
            )

        self.confirmed_alarms += 1
        if self.policy_mode == "latch":
            self.latched_active = True
            return PolicyDecision(
                raw_alarm=raw_alarm,
                confirmed_alarm=True,
                should_update=True,
                in_cooldown=False,
            )

        # Cooldown mode: trigger one update, reset detector & vote buffer, then cool down.
        self.detector.reset()
        self._recent_raw.clear()
        self.remaining_cooldown = int(self.cooldown_steps)
        return PolicyDecision(
            raw_alarm=raw_alarm,
            confirmed_alarm=True,
            should_update=True,
            in_cooldown=False,
        )

    def reset(self) -> None:
        self.detector.reset()
        self._recent_raw.clear()
        self.latched_active = False
        self.remaining_cooldown = 0


def build_drift_detector(
    detector_type: str,
    validation_errors: np.ndarray,
    threshold_sigma: float = 4.0,
    allowance_fraction: float = 1.0,
) -> CUSUMDriftDetector | PageHinkleyDriftDetector:
    """Factory for supported residual drift detectors."""
    if detector_type == "cusum":
        return CUSUMDriftDetector.fit(
            validation_errors,
            threshold_sigma=threshold_sigma,
            allowance_fraction=allowance_fraction,
        )
    if detector_type == "page_hinkley":
        return PageHinkleyDriftDetector.fit(
            validation_errors,
            threshold_sigma=threshold_sigma,
            allowance_fraction=allowance_fraction,
        )
    raise ValueError(f"Unsupported detector_type '{detector_type}'. Choose 'cusum' or 'page_hinkley'.")


def build_detector_policy(
    detector_type: str,
    validation_errors: np.ndarray,
    threshold_sigma: float = 4.0,
    allowance_fraction: float = 1.0,
    confirm_window: int = 1,
    confirm_required: int = 1,
    cooldown_steps: int = 0,
    policy_mode: str = "latch",
) -> DetectorPolicy:
    """Build a validated DetectorPolicy wrapping a calibrated base detector."""
    base = build_drift_detector(
        detector_type=detector_type,
        validation_errors=validation_errors,
        threshold_sigma=threshold_sigma,
        allowance_fraction=allowance_fraction,
    )
    return DetectorPolicy(
        detector=base,
        confirm_window=confirm_window,
        confirm_required=confirm_required,
        cooldown_steps=cooldown_steps,
        policy_mode=policy_mode,
    )


@dataclass(frozen=True)
class AlarmOutcome:
    """Structured scoring of confirmed alarm times against an optional known shock.

    Separates:
    - premature pre-shift alarms (`first_alarm < shock_at`)
    - valid nonnegative post-shift detection delay (`post_alarm - shock_at >= 0`)
    - missed post-shift detections (including latched premature alarms)
    - no-shift control false alarms (where post-shift delay is undefined)
    """
    first_alarm: int | None
    first_alarm_offset_signed: int | None
    detection_delay_steps: float
    detected_post_shift: bool
    premature_alarm: bool
    missed_detection: bool
    no_shift_false_alarm: bool
    false_alarm_count_before_shift: int
    detection_status: str


def score_alarm_outcome(
    alarm_times: list[int] | tuple[int, ...],
    shock_at: int | None,
    policy_mode: str = "latch",
) -> AlarmOutcome:
    """Score confirmed detector alarms without conflating premature alarms with delay."""
    sorted_alarms = sorted(int(t) for t in alarm_times)
    first_alarm = sorted_alarms[0] if sorted_alarms else None

    if shock_at is None:
        has_fa = len(sorted_alarms) > 0
        return AlarmOutcome(
            first_alarm=first_alarm,
            first_alarm_offset_signed=None,
            detection_delay_steps=float("nan"),
            detected_post_shift=False,
            premature_alarm=False,
            missed_detection=False,
            no_shift_false_alarm=has_fa,
            false_alarm_count_before_shift=len(sorted_alarms),
            detection_status="no_shift_false_alarm" if has_fa else "no_shift_clean",
        )

    shock = int(shock_at)
    pre_alarms = [t for t in sorted_alarms if t < shock]
    post_alarms = [t for t in sorted_alarms if t >= shock]
    offset_signed = (first_alarm - shock) if first_alarm is not None else None
    premature = len(pre_alarms) > 0

    if premature and policy_mode == "latch":
        # A latching policy that already fired before shock_at cannot legitimately detect the shock.
        return AlarmOutcome(
            first_alarm=first_alarm,
            first_alarm_offset_signed=offset_signed,
            detection_delay_steps=float("nan"),
            detected_post_shift=False,
            premature_alarm=True,
            missed_detection=True,
            no_shift_false_alarm=False,
            false_alarm_count_before_shift=len(pre_alarms),
            detection_status="premature_latched",
        )

    if post_alarms:
        delay = float(post_alarms[0] - shock)
        status = "premature_then_detected" if premature else "detected_post_shift"
        return AlarmOutcome(
            first_alarm=first_alarm,
            first_alarm_offset_signed=offset_signed,
            detection_delay_steps=delay,
            detected_post_shift=True,
            premature_alarm=premature,
            missed_detection=False,
            no_shift_false_alarm=False,
            false_alarm_count_before_shift=len(pre_alarms),
            detection_status=status,
        )

    return AlarmOutcome(
        first_alarm=first_alarm,
        first_alarm_offset_signed=offset_signed,
        detection_delay_steps=float("nan"),
        detected_post_shift=False,
        premature_alarm=premature,
        missed_detection=True,
        no_shift_false_alarm=False,
        false_alarm_count_before_shift=len(pre_alarms),
        detection_status="premature_latched" if premature else "missed",
    )


def _signed_location_scale_score(
    window_residuals: np.ndarray,
    sigma_floor: np.ndarray,
    quantile: float,
) -> float:
    """Compute a scale-free upper-quantile signed location-shift statistic.

    For each node n, computes |mean_w(r)| / max(std_w(r), sigma_floor[n]) over the
    trailing window of signed residuals r = pred - actual. Under pure zero-mean
    variance inflation, numerator and denominator scale together so the ratio
    stays approximately invariant; under a directional level shift, |mean_w(r)|
    grows while within-window std stays near baseline.
    """
    mean_r = np.mean(window_residuals, axis=0)
    std_r = np.std(window_residuals, axis=0, ddof=1)
    denom = np.maximum(std_r, sigma_floor)
    snr = np.abs(mean_r) / denom
    return float(np.quantile(snr, quantile))


@dataclass
class VarianceAwareDriftGate:
    """Causal location-vs-scale residual drift gate using a trailing signed-residual window.

    Warm-started strictly from validation signed residuals `[T_val, N]`. At each
    test step, receives only the newly revealed per-node signed residual vector
    `pred_z[t] - actual_z[t]` and never accesses shift metadata.
    """
    detector: CUSUMDriftDetector
    sigma_floor: np.ndarray
    window_size: int = 10
    quantile: float = 0.75
    confirm_window: int = 2
    confirm_required: int = 2
    _buffer: deque[np.ndarray] = field(init=False, repr=False)
    _recent_raw: deque[bool] = field(init=False, repr=False)
    latched_active: bool = False
    confirmed_alarms: int = 0
    last_score: float = float("nan")

    def __post_init__(self) -> None:
        if self.window_size < 3:
            raise ValueError(f"window_size must be >= 3; got {self.window_size}.")
        if not (0.0 < self.quantile <= 1.0):
            raise ValueError(f"quantile must be in (0, 1]; got {self.quantile}.")
        if self.confirm_window < 1:
            raise ValueError(f"confirm_window must be >= 1; got {self.confirm_window}.")
        if not (1 <= self.confirm_required <= self.confirm_window):
            raise ValueError(
                f"confirm_required must satisfy 1 <= confirm_required <= confirm_window "
                f"({self.confirm_window}); got {self.confirm_required}."
            )
        self._buffer = deque(maxlen=self.window_size)
        self._recent_raw = deque(maxlen=self.confirm_window)

    @classmethod
    def fit(
        cls,
        val_signed_residuals: np.ndarray,
        window_size: int = 10,
        quantile: float = 0.75,
        threshold_sigma: float = 4.0,
        allowance_fraction: float = 1.0,
        confirm_window: int = 2,
        confirm_required: int = 2,
    ) -> VarianceAwareDriftGate:
        """Calibrate baseline SNR distribution strictly from validation signed residuals."""
        arr = np.asarray(val_signed_residuals, dtype=float)
        if arr.ndim != 2:
            raise ValueError(f"val_signed_residuals must be 2D [time, nodes]; got shape {arr.shape}.")
        if not np.isfinite(arr).all():
            raise ValueError("val_signed_residuals contains NaN or inf.")
        if arr.shape[0] < window_size + 5:
            raise ValueError(
                f"Need at least window_size + 5 ({window_size + 5}) validation steps; got {arr.shape[0]}."
            )
        if window_size < 3:
            raise ValueError(f"window_size must be >= 3; got {window_size}.")
        if not (0.0 < quantile <= 1.0):
            raise ValueError(f"quantile must be in (0, 1]; got {quantile}.")
        th, al = _validate_detector_params(threshold_sigma, allowance_fraction)

        raw_std = np.std(arr, axis=0, ddof=1)
        sigma_floor = np.where(raw_std < 1e-8, 1e-3, raw_std).astype(float)

        val_scores = np.array(
            [
                _signed_location_scale_score(arr[i - window_size + 1:i + 1], sigma_floor, quantile)
                for i in range(window_size - 1, arr.shape[0])
            ],
            dtype=float,
        )
        base_detector = CUSUMDriftDetector.fit(val_scores, threshold_sigma=th, allowance_fraction=al)
        gate = cls(
            detector=base_detector,
            sigma_floor=sigma_floor,
            window_size=window_size,
            quantile=quantile,
            confirm_window=confirm_window,
            confirm_required=confirm_required,
        )
        # Warm-start the trailing buffer with the final validation residuals (strictly pre-test).
        for row in arr[-window_size:]:
            gate._buffer.append(row.copy())
        return gate

    @property
    def baseline_mean(self) -> float:
        return self.detector.baseline_mean

    @property
    def baseline_std(self) -> float:
        return self.detector.baseline_std

    def step(self, signed_residual: np.ndarray) -> PolicyDecision:
        """Process one newly revealed per-node signed residual vector causally."""
        vec = np.asarray(signed_residual, dtype=float).reshape(-1)
        if vec.shape != self.sigma_floor.shape:
            raise ValueError(
                f"Expected signed_residual shape {self.sigma_floor.shape}; got {vec.shape}."
            )
        if not np.isfinite(vec).all():
            return PolicyDecision(
                raw_alarm=False,
                confirmed_alarm=False,
                should_update=self.latched_active,
                in_cooldown=False,
            )

        self._buffer.append(vec.copy())
        if len(self._buffer) < self.window_size:
            return PolicyDecision(
                raw_alarm=False,
                confirmed_alarm=False,
                should_update=self.latched_active,
                in_cooldown=False,
            )

        window_arr = np.stack(list(self._buffer), axis=0)
        score = _signed_location_scale_score(window_arr, self.sigma_floor, self.quantile)
        self.last_score = score
        self.detector.update(score)
        raw_alarm = bool(self.detector.last_raw_alarm)

        if self.latched_active:
            return PolicyDecision(
                raw_alarm=raw_alarm,
                confirmed_alarm=False,
                should_update=True,
                in_cooldown=False,
            )

        self._recent_raw.append(raw_alarm)
        confirmed = sum(self._recent_raw) >= self.confirm_required
        if not confirmed:
            return PolicyDecision(
                raw_alarm=raw_alarm,
                confirmed_alarm=False,
                should_update=False,
                in_cooldown=False,
            )

        self.confirmed_alarms += 1
        self.latched_active = True
        return PolicyDecision(
            raw_alarm=raw_alarm,
            confirmed_alarm=True,
            should_update=True,
            in_cooldown=False,
        )

    def reset(self) -> None:
        self.detector.reset()
        self._buffer.clear()
        self._recent_raw.clear()
        self.latched_active = False
        self.last_score = float("nan")
