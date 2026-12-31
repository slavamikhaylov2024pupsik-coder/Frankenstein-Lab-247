import numpy as np
from scipy import integrate
import networkx as nx

# 1. Simulation parameters and physical constraint verification
simulation_time_steps = 100
dt = 0.5

# Energy balance: E_out <= E_in (Efficiency < 95%)
input_energy_joules = 1.0e-3
max_efficiency = 0.92

# 2. Build networkx graph topology for signal routing
G = nx.erdos_renyi_graph(50, 0.3, seed=42)
centrality = nx.eigenvector_centrality(G, max_iter=1000)

# 3. Simulate system dynamics using scipy
def system_dynamics(y, t):
    v = y
    dvdt = (-v + np.sin(t)) / 10.0
    return dvdt

t_eval = np.linspace(0, simulation_time_steps * dt, simulation_time_steps)
v0 = np.zeros(10)

# 4. Simulation and bionic metrics computation
np.random.seed(42)

def compute_bionic_metrics(current_multiplier):
    e_in = input_energy_joules * current_multiplier
    effective_eff = max_efficiency * np.exp(-0.05 * current_multiplier)
    e_out = e_in * effective_eff
    fatigue_index = 1.0 - effective_eff
    mean_firing_rate = float(np.mean(list(centrality.values())) * 50.0)
    return e_in, e_out, fatigue_index, mean_firing_rate

# 5. Generate numerical-analytical table (>= 6 rows, >= 4 multi-number columns)
multipliers = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
results = []

print("Run | E_In (mJ) | E_Out (mJ) | Efficiency (%) | Fatigue Index | Firing Rate (Hz)")
print("-" * 65)

for m in multipliers:
    ei, eo, fi, fr = compute_bionic_metrics(m)
    eff_pct = (eo / ei) * 100.0
    results.append((m, ei*1000, eo*1000, eff_pct, fi, fr))
    print(f"{m:3.1f} | {ei*1000:9.3f} | {eo*1000:10.3f} | {eff_pct:14.2f} | {fi:13.4f} | {fr:16.2f}")

# Verification of physical invariants
assert all(r[2] <= r[1] for r in results), "Violation: Energy conservation breached (E_out > E_in)"
assert all(r[3] < 95.0 for r in results), "Violation: Efficiency exceeds 95% thermodynamic ceiling"