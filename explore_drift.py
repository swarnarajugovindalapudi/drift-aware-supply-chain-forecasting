import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from drift_supply.drift import CUSUMDriftDetector

rng = np.random.default_rng(0)

# "Normal" errors, like the ones the detector saw during validation
normal = rng.normal(loc=0.37, scale=0.05, size=60)
detector = CUSUMDriftDetector.fit(normal, threshold_sigma=4.0, allowance_fraction=1.0)
print(f"Learned normal error : mean={detector.baseline_mean:.3f}, std={detector.baseline_std:.3f}")
print(f"Allowance (k)        : {detector.allowance:.3f}   <- ignore wobble up to this much")
print(f"Threshold (h)        : {detector.threshold:.3f}   <- alarm when the running score passes this")


def replay(errors, name):
    """Feed errors one at a time, like a live system, and record the score."""
    det = CUSUMDriftDetector.fit(normal, threshold_sigma=4.0, allowance_fraction=1.0)
    scores, first_alarm = [], None
    for step, e in enumerate(errors):
        alarm = det.update(e)
        scores.append(det.accumulator)
        if alarm and first_alarm is None:
            first_alarm = step
    print(f"{name}: first alarm at step {first_alarm}")
    return scores, first_alarm


# Case A: nothing changes (should NOT alarm)
calm = rng.normal(0.37, 0.05, size=120)
scores_a, _ = replay(calm, "A. No change        ")

# Case B: errors jump up at step 60, like a real drift
drift = np.concatenate([rng.normal(0.37, 0.05, 60), rng.normal(0.80, 0.08, 60)])
scores_b, alarm_b = replay(drift, "B. Jump at step 60  ")

# Case C: errors rise only slightly (inside the allowance)
small = np.concatenate([rng.normal(0.37, 0.05, 60), rng.normal(0.40, 0.05, 60)])
scores_c, _ = replay(small, "C. Tiny rise         ")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(drift, label="Forecast error")
axes[0].axvline(60, color="red", linestyle="--", label="True change")
axes[0].set_title("Error signal (case B)")
axes[0].set_xlabel("Step")
axes[0].legend()
axes[1].plot(scores_a, label="A: no change")
axes[1].plot(scores_b, label="B: jump")
axes[1].plot(scores_c, label="C: tiny rise")
axes[1].axhline(detector.threshold, color="black", linestyle=":", label="Alarm threshold")
axes[1].set_title("CUSUM running score")
axes[1].set_xlabel("Step")
axes[1].legend()
plt.tight_layout()
plt.savefig("cusum_demo.png")
print("Saved cusum_demo.png")