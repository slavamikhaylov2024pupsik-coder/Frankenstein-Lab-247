import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors
import pandas as pd

# Define molecular energy source (Pyrolobus-inspired catalyst)
smiles = "C1=CC=C(C=C1)O" # Phenol derivative as simple metabolic proxy
mol = Chem.MolFromSmiles(smiles)
mol_weight = Descriptors.MolWt(mol)
energy_in = mol_weight * 0.05 # Theoretical yield coefficient

def simulate_system(n_neurons=100, duration=100*b2.ms):
    b2.start_scope()
    tau = 20 * b2.ms
    eqs = '''
    dv/dt = (-(v + 70*b2.mV) + I) / tau : volt
    I : volt
    '''
    group = b2.NeuronGroup(n_neurons, eqs, threshold='v > -50*b2.mV', reset='v = -70*b2.mV', method='euler')
    group.v = -70 * b2.mV
    group.I = 15 * b2.mV
    
    mon = b2.SpikeMonitor(group)
    b2.run(duration)
    
    # Efficiency calculation
    energy_out = len(mon.t) * 0.01 
    efficiency = (energy_out / energy_in) * 100
    return efficiency, len(mon.t)

# Sweep and validation table
data = []
for i in range(1, 7):
    eff, spikes = simulate_system(n_neurons=i*50)
    data.append([i*50, spikes, energy_in, eff])

df = pd.DataFrame(data, columns=["Nodes", "Spikes", "E_in", "Efficiency"])
print(df.to_string(index=False))

# Constraint Validation
assert df['Efficiency'].max() < 95.0, "Efficiency exceeds physical bounds"
assert all(df['Efficiency'] > 0), "Energy conservation violated"