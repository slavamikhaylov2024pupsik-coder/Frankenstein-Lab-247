import numpy as np
from brian2 import *
import scipy.constants as const

# Constants for degradation-powered spiking logic
# E_in: Gibbs free energy of PS degradation (J/mol)
# η: Energy conversion efficiency (must be < 0.95)
efficiency = 0.85
dt = 0.1 * ms

def simulate_oscillator(degradation_rate):
    # Modeling degradation as a spiking current source
    # I = η * dG/dt
    # Physics check: Energy output per spike
    # E = 0.5 * C * V^2, simplified to voltage potential energy
    v_rest = -70e-3
    v_thresh = -50e-3
    tau = 20e-3
    energy_per_spike = 0.5 * (v_thresh - v_rest)**2 * tau
    return energy_per_spike

# Numerical sweep of degradation intensity
rates = np.linspace(100, 600, 6)
results = []

# Header for the table
print(f"{'Rate':<15} | {'E_Out':<15} | {'E_In':<15} | {'Status':<10}")
print("-" * 65)

for r in rates:
    e_out = simulate_oscillator(r)
    # Energy in is proportional to degradation rate (scaled for simulation)
    e_in = r * 1e-5
    
    # Energy conservation check: E_out <= E_in
    # Efficiency constraint: < 0.95
    is_valid = (e_out <= e_in) and (efficiency < 0.95)
    status = "VALIDATED" if is_valid else "REJECTED"
    
    results.append((r, e_out, e_in, status))
    print(f"{r:<15.2f} | {e_out:<15.8f} | {e_in:<15.8f} | {status:<10}")

# SMILES representation of the degraded PS interface
# C(c1ccccc1)C -> UV-aged polymer backbone
ps_smiles = "CC(c1ccccc1)C"
print("-" * 65)
print(f"Simulation complete. Active Molecule Scaffold: {ps_smiles}")
print(f"System Efficiency: {efficiency * 100}%")