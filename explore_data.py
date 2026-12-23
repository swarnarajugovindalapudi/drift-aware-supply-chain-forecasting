import matplotlib

matplotlib.use("Agg")  # save the picture to a file, no pop-up window
import matplotlib.pyplot as plt

from drift_supply.data import generate_synthetic_supply_chain

# 1. Create artificial demand data and the product graph
demand, adjacency, info = generate_synthetic_supply_chain(seed=42)
print("Demand shape (days, products):", demand.shape)
print("Graph shape (products, products):", adjacency.shape)
print("Products whose demand jumps:", info["affected_nodes"])

# 2. See who product 0 is connected to
neighbours = [j for j in range(24) if adjacency[0, j] > 0 and j != 0]
print("Neighbours of product 0:", neighbours)

# 3. Compare average demand before and after day 560
for node in (0, 20):
    before = demand[520:560, node].mean()
    after = demand[560:600, node].mean()
    print(f"Product {node}: before={before:.1f}, after={after:.1f}")

# 4. Plot the same two products
plt.figure(figsize=(10, 4))
plt.plot(range(500, 640), demand[500:640, 0], label="Product 0 (affected)")
plt.plot(range(500, 640), demand[500:640, 20], label="Product 20 (not in shifted group)")
plt.axvline(560, color="red", linestyle="--", label="Change happens")
plt.xlabel("Day")
plt.ylabel("Demand")
plt.legend()
plt.tight_layout()
plt.savefig("demand_plot.png")
print("Saved demand_plot.png")