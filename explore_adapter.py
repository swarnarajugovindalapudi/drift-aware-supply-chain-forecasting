import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from drift_supply.online import NodeAffineAdapter

# A pretend "frozen model" for ONE product, in standardized units.
# It predicts a weekly wave around 0, which was right before the change.
days = np.arange(150)
base_pred = np.sin(2 * np.pi * days / 7)

# Reality: same wave, but from day 50 demand jumps up by 1.5 (a drift)
shift = 1.5
target = base_pred + np.where(days >= 50, shift, 0.0)

adapter = NodeAffineAdapter(num_nodes=1, learning_rate=0.015)
frozen_err, adapted_err, bias_history, scale_history = [], [], [], []

for t in days:
    b = np.array([base_pred[t]])
    y = np.array([target[t]])
    adapted = adapter.predict(b)                 # 1. predict first
    frozen_err.append(abs(b[0] - y[0]))
    adapted_err.append(abs(adapted[0] - y[0]))   # 2. then the truth arrives
    adapter.update(b, y)                         # 3. only now learn from it
    bias_history.append(adapter.bias[0])
    scale_history.append(adapter.scale[0])

print("Average error on days 50-59  : frozen = %.2f | adapted = %.2f"
      % (np.mean(frozen_err[50:60]), np.mean(adapted_err[50:60])))
print("Average error on days 140-149: frozen = %.2f | adapted = %.2f"
      % (np.mean(frozen_err[140:150]), np.mean(adapted_err[140:150])))
print("Learned bias  after 150 days : %.2f (true shift was %.1f)" % (adapter.bias[0], shift))
print("Learned scale after 150 days : %.2f (started at 1.00)" % adapter.scale[0])
print("Updates performed:", adapter.update_count)

# What if the drift is too big for the safety limits?
big = NodeAffineAdapter(num_nodes=1, learning_rate=0.015)
for t in days:
    b = np.array([base_pred[t]])
    y = np.array([base_pred[t] + 6.0])   # huge jump
    big.update(b, y)
print("\nHuge shift of 6.0 -> bias is capped at %.2f (limit %.1f)" % (big.bias[0], big.max_abs_bias))

plt.figure(figsize=(10, 4))
plt.plot(days, frozen_err, label="Frozen model error")
plt.plot(days, adapted_err, label="Adapted model error")
plt.axvline(50, color="red", linestyle="--", label="Change happens")
plt.xlabel("Day")
plt.ylabel("Absolute error")
plt.legend()
plt.tight_layout()
plt.savefig("adapter_demo.png")
print("Saved adapter_demo.png")