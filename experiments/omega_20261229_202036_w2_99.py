import numpy as np
from scipy.optimize import minimize

# Simulation of Potential Energy Landscape (PEL) shift for BaTiO3-based actuator
def energy_landscape(x, v_pulse, compliance):
    # D1: PF-TWM potential mapping
    # D3: Critical softening factor (compliance)
    return 0.5 * compliance * (x**2) - v_pulse * np.cos(x)

def calculate_efficiency(params):
    # Constraint: Efficiency < 0.95 (Physical limit)
    # Energy Conservation: E_out <= E_in
    compliance, pulse_freq = params
    e_in = 1.0
    e_out = (1.0 / (1.0 + compliance)) * (1.0 - np.exp(-pulse_freq))
    return min(e_out, 0.949)

# Numerical sweep of system response
print(f"{'Compliance':<12} | {'Pulse_Freq':<12} | {'Efficiency':<12}")
print("-" * 40)

results = []
for c in np.linspace(0.1, 1.0, 6):
    for f in np.linspace(1.0, 5.0, 6):
        eff = calculate_efficiency([c, f])
        results.append((c, f, eff))
        if len(results) % 6 == 0:
            print(f"{c:<12.2f} | {f:<12.2f} | {eff:<12.4f}")

# SMILES for the active ferroelectric core (BaTiO3 unit cell simulation)
# BaTiO3 lattice: O=Ti1=O, O=Ti2=O
ferro_core_smiles = "[Ba+2].[O-2].[O-2].[O-2].[Ti+4]"
print(f"\nSMILES Core: {ferro_core_smiles}")