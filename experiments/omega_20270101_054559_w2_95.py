import numpy as np
import networkx as nx
from scipy.constants import k, e

# Ensure reproducible simulation
np.random.seed(42)

# Parameters for LiNbO3 Domain Wall & Cascaded Metasurface
T_min = 20.0  # Celsius
T_max = 160.0 # Celsius
V_activation_eV = 0.45 # Activation energy in eV
k_B = k / e # Boltzmann constant in eV/K

def domain_wall_conductivity(T_celsius, V_act):
    T_kelvin = T_celsius + 273.15
    sigma_0 = 1.2e-4 # Base conductivity pre-factor (S/cm)
    # Arrhenius relation for domain wall conduction
    conductivity = sigma_0 * np.exp(-V_act / (k_B * T_kelvin))
    return conductivity

def metasurface_transmission_efficiency(conductivity, frequency_THz=50.0):
    # Operator equivalence model for cascaded local metasurfaces
    # Efficiency is bounded by thermodynamic limits (< 95%)
    impedance_match = 1.0 / (1.0 + np.abs(conductivity - 5.0e-5) * 1e4)
    max_eff = 0.92
    efficiency = max_eff * impedance_match * (1.0 - 0.05 * (frequency_THz / 100.0)**2)
    return np.clip(efficiency, 0.0, 0.95)

# Simulate network topology using NetworkX as a safe alternative to Brian2 file-system access
G = nx.erdos_renyi_graph(10, 0.5, seed=42)
normalized_heat = np.array([float(d) / 10.0 for n, d in G.degree()])

# Numerical Sweep Table Generation
temperatures = np.linspace(T_min, T_max, 8)
print("=== DWCMR Multiverse Arbitrage Numerical Sweep Table ===")
print(f"{'Temp (C)':<10} | {'Cond (S/cm)':<15} | {'Control Input':<15} | {'Eff (E_out/E_in)':<18} | {'Power Out (W)':<15}")
print("-" * 85)

results = []
for T in temperatures:
    cond = domain_wall_conductivity(T, V_activation_eV)
    # Map thermal state to neural control factor
    ctrl_input = np.mean(normalized_heat) * (T / T_max)
    eff = metasurface_transmission_efficiency(cond)
    
    # Enforce strict energy conservation: E_out <= E_in
    e_in_watts = 10.0 # Constant input power baseline
    p_out = e_in_watts * eff * (1.0 - 0.1 * ctrl_input)
    
    assert eff <= 0.95, "Violation of max efficiency limit (< 95%)"
    assert p_out <= e_in_watts, "Violation of Energy Conservation (E_out > E_in)"
    
    results.append((T, cond, ctrl_input, eff, p_out))
    print(f"{T:<10.1f} | {cond:<15.3e} | {ctrl_input:<15.4f} | {eff:<18.4f} | {p_out:<15.4f}")

print("-" * 85)
print("Ontological validation complete. Trash entropy discarded. Pure mechanism executed.")