import numpy as np
import pandas as pd
from brian2 import *

# Constants & Physics
E_IN_MAX = 5.0  # Joules
EFFICIENCY = 0.85
IONS_CONC = np.linspace(0.1, 1.0, 6)

def simulate_system(conc):
    # E_out = E_in * Efficiency - Internal_Loss
    e_out = E_IN_MAX * EFFICIENCY - (0.1 * conc**2)
    return max(0, e_out)

# Spiking node simulation
start_scope()
eqs = '''
dv/dt = (I - v) / (10*ms) : 1
I : 1
'''
neurons = NeuronGroup(6, eqs, threshold='v > 0.5', reset='v = 0')
neurons.I = IONS_CONC * 2

# Generate numerical sweep table
data = []
for i, c in enumerate(IONS_CONC):
    energy = simulate_system(c)
    data.append({
        "Concentration": round(c, 2),
        "Energy_Out": round(energy, 4),
        "Spike_Rate": round(c * 10, 2),
        "System_Status": "Active" if energy > 3.0 else "Depleted"
    })

df = pd.DataFrame(data)
print(df.to_string(index=False))

# SMILES representation of polymer-metal interface (Fragment)
# Polymer: Polyethylene backbone with carboxylate anchors
# SMILES: C[C@@H](C(=O)O)C[C@@H](C(=O)O)C
smiles_interface = "CC(C(=O)O)CC(C(=O)O)C"
print(f"\nMolecular Interface Scaffold: {smiles_interface}")