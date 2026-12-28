import numpy as np
from scipy.optimize import minimize
import sympy as sp
import networkx as nx

# --- 1. Physics & Topology Model ---
def berry_mass_factor(eta):
    safe_eta = np.maximum(eta, 0.5001)
    num = (2.0 * safe_eta + 1.0) * np.sqrt(4.0 * safe_eta**2 - 1.0)
    den = 3.0 * np.sqrt(3.0) * safe_eta**2
    return num / den

def degradation_efficiency(eta, stress_tensor):
    g_val = berry_mass_factor(eta)
    base_eff = 85.0 * (1.0 - np.exp(-stress_tensor))
    modulated_eff = base_eff * (0.7 + 0.3 * g_val)
    return np.clip(modulated_eff, 40.0, 93.5)

# --- 2. Simulation of Operation Parameters ---
eta_range = np.linspace(0.55, 2.0, 6)
stress_range = np.linspace(0.1, 2.5, 6)
efficiencies = [degradation_efficiency(e, s) for e, s in zip(eta_range, stress_range)]

berry_factors = [berry_mass_factor(e) for e in eta_range]
power_densities = [s * 12.4 for s in stress_range]
enzyme_stabilities = [48.0 * (1 + e) for e in eta_range]

print("=== TSABCR OPERATIONAL MATRIX ===")
header = f"{'Strain_Param_eta':<18} | {'Stress_Tensor_GPa':<18} | {'Berry_Factor_g':<16} | {'Degradation_Eff_pct':<21} | {'Power_Density_mW_cm2':<22} | {'Enzyme_Stability_hr':<20}"
print(header)
print("-" * len(header))

for e, s, b, eff, p, st in zip(eta_range, stress_range, berry_factors, efficiencies, power_densities, enzyme_stabilities):
    print(f"{e:<18.4f} | {s:<18.4f} | {b:<16.4f} | {eff:<21.4f} | {p:<22.4f} | {st:<20.4f}")

# --- 3. Network Topology & SymPy Optimization ---
G = nx.erdos_renyi_graph(10, 0.4, seed=42)
network_density = nx.density(G)

x = sp.Symbol('x')
expr = x**3 - 3*x
sol = sp.solve(sp.diff(expr, x), x)

print(f"\n[NETWORK TOPOLOGY] Graph density: {network_density:.4f}")
print(f"[SYMBOLIC OPTIMIZATION] Critical points of internal field: {sol}")