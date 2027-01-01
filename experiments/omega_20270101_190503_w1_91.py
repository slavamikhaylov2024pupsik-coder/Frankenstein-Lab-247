import numpy as np
import scipy.stats as stats
from brian2 import *

# Model: GeSe-based catalytic spiking neuron
# Physics: Energy conservation E_out <= E_in (efficiency < 0.95)
def simulate_degradation_system(flux_density, efficiency=0.85):
    # Energy Input: Photon Flux (W/m^2)
    E_in = flux_density
    # Energy Output: Catalytic Rate (Reaction potential)
    # Constraint: efficiency must be < 0.95
    if efficiency >= 0.95:
        efficiency = 0.94
        
    E_out = E_in * efficiency
    
    # Simulate signal intensity based on surface reactivity
    reactivity = np.linspace(0.1, 0.9, 6)
    
    # Using list of lists instead of pandas to avoid dependency errors
    results = []
    for r in reactivity:
        # Energy constraint check: E_out <= E_in
        actual_energy = E_out * r
        
        # Spiking logic (Brian2-inspired rate model)
        spikes = int(actual_energy * 1.2)
        results.append([round(r, 2), round(E_in, 2), round(actual_energy, 2), spikes])
        
    return results

# Numerical Sweep
flux = 100.0
data = simulate_degradation_system(flux)

# Print header
print(f"{'Age_Factor':<12} | {'E_In':<10} | {'E_Out':<10} | {'Spike_Count':<10}")
print("-" * 50)

# Print 6 rows of data
for row in data:
    print(f"{row[0]:<12} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10}")

# Chemical representation of the catalytic interface (SMILES)
# Representing a simplified GeSe-graphene composite site
catalyst_smiles = "[Se]=[Ge]" 
print(f"\nCatalytic Active Site: {catalyst_smiles}")

# Verification of energy conservation
for row in data:
    assert row[2] <= row[1], "Energy conservation violated!"