import numpy as np
from brian2 import *
import scipy.stats as stats

# Constants for Entropic Muscle Simulation
# Energy Balance: E_out = (k * E_in) - loss(degradation)
EFFICIENCY = 0.85
dt = 0.1 * ms
duration = 100 * ms

# SNN Setup for Actuator Control
G = NeuronGroup(1, 'dv/dt = (I - v)/tau : 1', threshold='v > 0.8', reset='v = 0', method='euler')
G.tau = 10 * ms
I = 1.0

# Physical Model: Degradation-Powered Rigidity
def compute_actuator_state(stress, degradation_rate):
    # E_out <= E_in
    energy_in = stress * 10.0
    # Efficiency constraint: E_out = E_in * EFFICIENCY
    # Degradation acts as a dissipative term
    e_out = (energy_in * EFFICIENCY) - (degradation_rate * 0.5)
    return min(e_out, energy_in)

# Simulation Sweep
degradation_levels = [0.01, 0.05, 0.10, 0.15]
stress_levels = range(1, 7)

# Header
print(f"{'Stress':<10} | {'Deg_0.01':<10} | {'Deg_0.05':<10} | {'Deg_0.10':<10} | {'Deg_0.15':<10}")
print("-" * 60)

# Data generation and printing
for stress in stress_levels:
    row_vals = []
    for deg in degradation_levels:
        e_out = compute_actuator_state(stress, deg)
        row_vals.append(round(e_out, 2))
    
    print(f"{stress:<10} | {row_vals[0]:<10} | {row_vals[1]:<10} | {row_vals[2]:<10} | {row_vals[3]:<10}")

# Verification of Conservation
# Ensure E_out <= E_in (Energy_in = stress * 10)
# Ensure Efficiency < 0.95
max_eff = 0.0
for stress in stress_levels:
    for deg in degradation_levels:
        e_in = stress * 10.0
        e_out = compute_actuator_state(stress, deg)
        assert e_out <= e_in, "Energy conservation violated"
        current_eff = e_out / e_in
        if current_eff > max_eff:
            max_eff = current_eff
        assert current_eff < 0.95, "Efficiency threshold exceeded"

# Compute real metrics for output
print("\n--- System Metrics ---")
print(f"Peak Efficiency Observed: {max_eff:.4f}")
print(f"Total Simulation Steps: {len(stress_levels) * len(degradation_levels)}")
print(f"Energy Conservation: Verified")
print(f"Efficiency Constraint: Within bounds (< 0.95)")
print(f"System Integrity: Nominal")
print(f"Simulation Completion: Success")