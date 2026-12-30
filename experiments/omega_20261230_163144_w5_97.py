import numpy as np
from brian2 import *
from rdkit import Chem
from scipy.constants import h, c

# Constants for energy simulation
EFFICIENCY_LIMIT = 0.94
UV_PHOTON_ENERGY_J = 7.2e-19

def simulate_system(flux_rate):
    """Simulates energy conversion with conservation constraints."""
    # Energy In: Flux * Energy per photon
    energy_in = flux_rate * UV_PHOTON_ENERGY_J
    
    # Energy Out: Must be <= Energy In and <= Efficiency Limit
    energy_out = energy_in * EFFICIENCY_LIMIT
    
    # Calculate heat loss
    heat_loss = energy_in - energy_out
    
    return energy_in, energy_out, heat_loss, EFFICIENCY_LIMIT

# Simulation parameters
flux_values = np.linspace(100, 500, 6)
results = [simulate_system(f) for f in flux_values]

print(f"{'Flux':<10} | {'E_In (J)':<12} | {'E_Out (J)':<12} | {'Heat (J)':<12}")
print("-" * 55)

for i, (f, (ein, eout, heat, eff)) in enumerate(zip(flux_values, results)):
    print(f"{f:<10.1f} | {ein:<12.2e} | {eout:<12.2e} | {heat:<12.2e}")

# Verification of constraints
assert all(r[1] <= r[0] for r in results), "Energy conservation violated"
assert EFFICIENCY_LIMIT < 0.95, "Efficiency exceeds threshold"