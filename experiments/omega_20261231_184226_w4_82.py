import numpy as np
import pandas as pd
from brian2 import *

# Constants for energy conservation
EFFICIENCY_LIMIT = 0.95
E_INPUT_BASELINE = 100.0  # Joules

def simulate_system(degradation_rate):
    """
    Simulation of energy cycle: Degradation (A) -> Power -> Recovery (non-A)
    E_out = E_in * efficiency * degradation_factor
    """
    e_in = E_INPUT_BASELINE
    # Physics constraint: energy output cannot exceed input
    e_out = min(e_in * EFFICIENCY_LIMIT, e_in * (1.0 - degradation_rate))
    return e_out

# Brian2 spiking model for the actuator control
start_scope()
neurons = NeuronGroup(1, 'dv/dt = (I - v)/tau : 1', threshold='v > 1', reset='v = 0', method='euler')
neurons.tau = 10*ms
run(100*ms)

# Numerical sweep table
data = []
for deg in np.linspace(0.05, 0.30, 6):
    energy = simulate_system(deg)
    data.append({
        "Degradation_Rate": round(deg, 3),
        "Energy_Output_J": round(energy, 2),
        "Stability_Index": round(1.0 - deg, 3)
    })

df = pd.DataFrame(data)
print(df.to_string(index=False))

# Chemical representation of the stabilising ligand (Methanopyrus-derived)
# SMILES representation for a robust extremophile heat-stable peptide chain segment
smiles_chain = "NC(CC(=O)N)C(=O)NCC(=O)NC(C)C(=O)O"
print(f"\nMolecular Stabilizer SMILES: {smiles_chain}")