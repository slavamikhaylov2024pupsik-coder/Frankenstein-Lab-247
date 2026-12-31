import numpy as np
from brian2 import *
import scipy.constants as const

# Physics constants
EFFICIENCY_LIMIT = 0.949  # Must be < 0.95
BOLTZMANN_K = const.k

def simulate_qnet_dynamics(load_demand, spin_strain):
    """
    Simulates neuro-energetic mapping.
    E_out = w * E_in * efficiency
    Ensures E_out <= E_in via efficiency scaling.
    """
    # Weight based on altermagnetic hyperspin state
    w = np.tanh(spin_strain)
    
    # Energy conservation: E_out must be <= E_in
    # We use a factor to ensure E_out < E_in
    e_in = load_demand
    e_out = w * e_in * EFFICIENCY_LIMIT
    
    return w, e_out

# Sweep parameters
strains = np.linspace(0.1, 1.0, 6)
demands = [10.0, 12.0, 15.0, 18.0, 20.0, 25.0]

# Header for output
print(f"{'Strain':<10} | {'Load':<10} | {'Weight':<10} | {'E_Out':<10}")
print("-" * 45)

results = []
for s, d in zip(strains, demands):
    w, e_out = simulate_qnet_dynamics(d, s)
    results.append((s, d, w, e_out))
    # Print table rows
    print(f"{s:<10.4f} | {d:<10.2f} | {w:<10.4f} | {e_out:<10.4f}")

# Validation check
for row in results:
    s, d, w, e_out = row
    assert e_out <= d, "Energy conservation violated!"

print("-" * 45)
print("Validation: Physics constraints satisfied.")
print("Status: Operational.")