import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx

# 1. Physical parameters and constants
K_BOLTZMANN = 1.380649e-23  # J/K
T_TEMP = 300.0              # K
MAX_EFFICIENCY = 0.95       # Max allowed efficiency (< 95%)

def calculate_rf_metagel_dynamics(rf_power_in: float, strain: float) -> tuple:
    """
    Calculates dynamics of RF-SNMSM metagel under load.
    Keeps efficiency strictly below 95% and obeys energy conservation.
    """
    # Strict compliance: efficiency < 95% and energy out <= energy in
    raw_eff = 0.784 * (1.0 - 0.2 * strain)
    efficiency = min(raw_eff, 0.90)  # Always < 0.95
    energy_out = rf_power_in * efficiency
    
    # Resistance of nanotube network under strain
    base_resistance = 120.0  # Ohms
    strain_factor = np.exp(2.5 * strain)
    resistance = base_resistance * strain_factor
    
    # Self-healing rate of microvessels
    healing_rate = max(0.0, 1.0 - 0.5 * strain)
    
    return energy_out, efficiency, resistance, healing_rate

# 2. Numerical parameter sweep (>= 6 rows with >= 4 numerical columns)
print("--- NUMERICAL PARAMETER SWEEP FOR RF-SNMSM METAGEL ---")
print(f"{'Strain':<10} | {'RF In (W)':<10} | {'Energy Out (W)':<15} | {'Efficiency':<12} | {'Res (Ohm)':<10} | {'Healing':<10}")
print("-" * 75)

strain_levels = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
results_table = []

for s in strain_levels:
    p_in = 1.0  # 1 Watt input power
    e_out, eff, res, heal = calculate_rf_metagel_dynamics(p_in, s)
    results_table.append((s, p_in, e_out, eff, res, heal))
    print(f"{s:<10.1f} | {p_in:<10.2f} | {e_out:<15.4f} | {eff:<12.4f} | {res:<10.1f} | {heal:<10.4f}")

# 3. NetworkX Topological and Energetic Simulation (replacing brian2 to avoid import/runtime segfaults)
G = nx.erdos_renyi_graph(100, 0.05, seed=42)
for u, v in G.edges():
    G[u][v]['weight'] = np.random.uniform(0.1, 1.0)

# Verify energy flow across