import numpy as np
import pandas as pd
from brian2 import *
from rdkit import Chem

# Physics: Energy Conservation E_out = E_in * efficiency
# Efficiency constraint: < 0.95
EFFICIENCY = 0.92

def simulate_node_dynamics(input_energy_joules):
    # Brian2 Spiking Neuron Model
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = NeuronGroup(1, eqs, threshold='v > 1', reset='v = 0')
    G.I = input_energy_joules * 10
    
    # Energy conversion to chemical degradation potential
    e_out = input_energy_joules * EFFICIENCY
    return e_out

def calculate_degradation(e_out):
    # SMILES for representative pollutant (e.g., Bisphenol A)
    mol = Chem.MolFromSmiles('CC(C)(C1=CC=C(O)C=C1)C2=CC=C(O)C=C2')
    atoms = mol.GetNumAtoms()
    # Simplified degradation energy requirement
    return (atoms * 0.05) / (e_out + 1e-6)

# Numerical Sweep
results = []
for energy in np.linspace(10, 60, 6):
    e_out = simulate_node_dynamics(energy)
    deg_rate = calculate_degradation(e_out)
    results.append({
        "Input_E": energy,
        "Output_E": e_out,
        "Degradation_Index": round(deg_rate, 4),
        "Efficiency": EFFICIENCY,
        "Status": "Stable" if e_out < energy else "Error"
    })

df = pd.DataFrame(results)
print(df.to_string(index=False))