import numpy as np
import torch

from drift_supply.data import Standardizer, generate_synthetic_supply_chain, normalize_adjacency
from drift_supply.models import GraphTemporalForecaster, count_trainable_parameters

# 1. Data, split in time order. Training uses days before 400 only.
demand, adjacency, info = generate_synthetic_supply_chain(seed=42)
train_end, lookback = 400, 14

# 2. Standardize using TRAINING days only (no peeking at the future)
scaler = Standardizer.fit(demand[:train_end])
demand_z = scaler.transform(demand)
print("Product 0 mean/std from training days:", scaler.mean[0].round(1), scaler.scale[0].round(1))
print("Standardized product 0, days 0-4:", demand_z[:5, 0].round(2))

# 3. One training example = 14 past days -> predict day 400's demand
target_day = 400
x = demand_z[target_day - lookback : target_day]  # shape (14, 24)
print("\nOne input window shape (days, products):", x.shape)
print("Target is day", target_day, "-> the model never sees it")

# 4. The graph: normalized adjacency, each row sums to 1
a_norm = normalize_adjacency(adjacency)
print("Row 0 of normalized graph (non-zero):", a_norm[0][a_norm[0] > 0].round(2))
print("Row 0 sums to:", a_norm[0].sum().round(2))

# 5. Run the (untrained) model on this window
x_t = torch.tensor(x, dtype=torch.float32).unsqueeze(0)  # add batch dimension -> (1, 14, 24)
a_t = torch.tensor(a_norm, dtype=torch.float32)
torch.manual_seed(0)
graph_model = GraphTemporalForecaster(hidden_size=32, use_graph=True)
temporal_model = GraphTemporalForecaster(hidden_size=32, use_graph=False)
out = graph_model(x_t, a_t)
print("\nModel input shape :", tuple(x_t.shape), "(batch, days, products)")
print("Model output shape:", tuple(out.shape), "(batch, products) = one forecast per product")

# 6. Size of each model
print("\nGraph model parameters   :", count_trainable_parameters(graph_model))
print("Temporal-only parameters :", count_trainable_parameters(temporal_model))

# 7. See the neighbour channel the graph model builds for product 0
neighbor = torch.einsum("nm,blm->bln", a_t, x_t)
print("\nProduct 0, last day: own value =", x_t[0, -1, 0].item().__round__(2),
      "| neighbour average =", neighbor[0, -1, 0].item().__round__(2))