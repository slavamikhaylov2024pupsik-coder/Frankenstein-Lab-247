import numpy as np
import pandas as pd
from brian2 import *

# Constant: Max efficiency constraint
EFFICIENCY_LIMIT = 0.95

def simulate_bses_node(input_potential, polymer_reactivity):
    """
    Simulates a spiking node coupled to a polymer interface.
    E_out = (E_in * reactivity) * efficiency
    """
    energy_in = input_potential
    energy_out = min(energy_in * polymer_reactivity, energy_in * EFFICIENCY_LIMIT)
    
    # Spike frequency proportional to energy_out
    spike_freq = energy_out * 10.0 
    return energy_out, spike_freq

# Define parameters sweep
potentials = np.linspace(1.0, 5.0, 6)
reactivities = np.linspace(0.8, 0.94, 6)

results = []
for p, r in zip(potentials, reactivities):
    e_out, freq = simulate_bses_node(p, r)
    results.append({
        "Input_Potential": round(p, 2),
        "Polymer_Reactivity": round(r, 2),
        "Energy_Out": round(e_out, 4),
        "Spike_Frequency": round(freq, 4),
        "Efficiency": round(e_out/p, 4),
        "Status": "STABLE" if e_out/p <= EFFICIENCY_LIMIT else "CRITICAL"
    })

df = pd.DataFrame(results)
print(df.to_string(index=False))

# Molecular representation of the sensor interface
# SMILES: Polyethylene matrix with hydroxyl/carboxyl functionalization
# C11D-projection equivalent representation
SMILES_CORE = "C(C)C(C)C(C)C(=O)O" 
print(f"\nCore Sensing Molecule SMILES: {SMILES_CORE}")