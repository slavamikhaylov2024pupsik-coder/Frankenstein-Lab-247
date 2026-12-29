import numpy as np
import pandas as pd
from brian2 import *

# Constants for energy conservation and material constraints
EFFICIENCY_LIMIT = 0.95
BOLTZMANN_K = 1.38e-23

def simulate_actuator_efficiency(input_energy_range):
    """
    Simulates the energy transduction of a piezoelectric-meta-actuator.
    E_out = E_in * Efficiency * (1 - Entropy_Loss)
    """
    data = []
    for e_in in input_energy_range:
        # Efficiency degradation due to mechanical mismatch (D3)
        # Higher energy input increases thermal noise, lowering efficiency
        efficiency = EFFICIENCY_LIMIT * np.exp(-1e-6 * e_in / BOLTZMANN_K)
        e_out = e_in * efficiency
        
        # Calculate spiking activity for control (D2)
        # Using a simple Leaky Integrate-and-Fire model for the controller
        v_threshold = 1.0
        spikes = np.floor(e_out / v_threshold)
        
        data.append({
            "E_in_J": e_in,
            "E_out_J": round(e_out, 4),
            "Efficiency": round(efficiency, 4),
            "Control_Spikes": int(spikes),
            "Thermal_Loss_J": round(e_in - e_out, 4)
        })
    return pd.DataFrame(data)

# Numerical sweep of energy input
input_energies = np.linspace(1e-19, 6e-19, 6)
results = simulate_actuator_efficiency(input_energies)

print("--- Actuator Performance Sweep ---")
print(results.to_string(index=False))

# Validation of physics conservation
assert all(results['E_out_J'] <= results['E_in_J']), "Energy conservation violated!"
assert all(results['Efficiency'] <= EFFICIENCY_LIMIT), "Efficiency limit exceeded!"

# Representing the material core via SMILES (Perovskite structure motif)
# BaTiO3 lattice represented as a cluster node
smiles_core = "[Ba+2].[O-2].[O-2].[O-2].[Ti+4]"
print(f"\nCore Material Representation (SMILES): {smiles_core}")