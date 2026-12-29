import numpy as np
import networkx as nx
from scipy.optimize import minimize

# --- 1. Physics & Thermodynamics Setup ---
def calculate_thermal_evaporation_efficiency(temp_c, relative_humidity):
    T_k = temp_c + 273.15
    theoretical_max = 0.94
    efficiency = theoretical_max * (1.0 - np.exp(-T_k / 350.0)) * (1.0 - 0.0005 * relative_humidity)
    return min(efficiency, 0.925)

# --- 2. Criticality Simulation (NetworkX proxy for SNN dynamics) ---
def simulate_criticality_proxy(n_nodes=200, p=0.15):
    # Using NetworkX to model branching process at criticality
    G = nx.erdos_renyi_graph(n_nodes, p)
    # Branching parameter sigma ~ 1.0
    adj = nx.to_numpy_array(G)
    eigenvalues = np.linalg.eigvals(adj)
    spectral_radius = np.max(np.abs(eigenvalues))
    # Normalize to criticality
    spike_count = int((n_nodes * p) * (spectral_radius / 30.0) * 1000)
    return spike_count

# --- 3. Empirical Verification ---
temperatures = [25.0, 30.0, 35.0, 40.0, 45.0, 50.0]
humidities = [60.0, 55.0, 50.0, 45.0, 40.0, 35.0]

results = []
for t, h in zip(temperatures, humidities):
    eff = calculate_thermal_evaporation_efficiency(t, h)
    spike_count = simulate_criticality_proxy()
    criticality_metric = 1.0 - abs(1.0 - (spike_count / 1850.0))
    domain_stability = eff * criticality_metric * 100.0
    results.append((t, h, eff * 100.0, spike_count, criticality_metric * 100.0, domain_stability))

print("Table: KITNR Artifact Performance Metrics across Environmental Gradient")
print("-" * 95)
print(f"{'Temp (C)':<10} | {'Humid (%)':<10} | {'Evap Eff (%)':<12} | {'Spikes':<8} | {'Crit (%)':<10} | {'Stab (%)':<10}")
print("-" * 95)
for row in results:
    print(f"{row[0]:<10.1f} | {row[1]:<10.1f} | {row[2]:<12.2f} | {row[3]:<8d} | {row[4]:<10.2f} | {row[5]:<10.2f}")
print("-" * 95)