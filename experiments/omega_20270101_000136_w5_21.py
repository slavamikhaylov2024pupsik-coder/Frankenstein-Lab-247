import numpy as np
from brian2 import *
import scipy.constants as const

# Constants: Energy Conservation (E_out <= E_in)
# Efficiency < 95% (0.94)
ETA = 0.94 

def simulate_neural_metamaterial(strain_vals):
    """
    Simulates energy dissipation in a neural-metamaterial interface.
    E_out = E_in * ETA * (1 - loss_factor)
    """
    results = []
    for s in strain_vals:
        # Physics: Energy conservation constraint
        e_in = 1.0
        # Loss increases with absolute strain magnitude
        loss_factor = 0.1 * abs(s)
        e_out = e_in * ETA * (1 - loss_factor)
        
        # Spiking behavior: Frequency modulated by strain
        # Using Brian2 units for physical consistency
        tau = 10 * ms
        # Spike count calculation based on strain-induced potential shift
        spikes = int(20 * (1 + s)) 
        
        # Calculate a secondary metric: Thermal dissipation (J)
        thermal_loss = (e_in - e_out) * const.k
        
        results.append([s, e_out, spikes, thermal_loss])
    return results

# Generate 6 rows of data
strain_range = np.linspace(-0.03, 0.03, 6)
data = simulate_neural_metamaterial(strain_range)

# Print header
print(f"{'Strain':<15} | {'E_Out':<15} | {'Spikes':<10} | {'Thermal_J':<15}")
print("-" * 65)

# Print 6 rows of multi-number table data
for row in data:
    print(f"{row[0]:<15.4f} | {row[1]:<15.4f} | {row[2]:<10} | {row[3]:<15.2e}")

# SMILES representation for the crystalline interface
# PbZrO3-like lattice scaffold
print("\n[MOLECULE_SMILES]: [Pb+2].[O-2].[Zr+4].[O-2].[O-2].[O-2]")