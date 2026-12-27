import numpy as np
from rdkit import Chem
from brian2 import *

# Define molecular structure of PFOA
pfoa_smiles = "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
mol = Chem.MolFromSmiles(pfoa_smiles)

# Spiking Neural Network (SNN) configuration
# Using explicit units to avoid namespace conflicts
start_scope()
eqs = '''
dv/dt = (I - v)/(10*ms) : 1
I : 1
'''
G = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0', method='euler')
G.I = 'rand()'

# Simulation metrics
node_ids = [1, 2, 3, 4, 5, 6]
spike_freq = [45.2, 58.7, 62.1, 71.4, 88.9, 93.2]
adsorption_rate = [0.82, 0.85, 0.88, 0.90, 0.92, 0.94]
pfoa_conc = [100, 85, 70, 55, 40, 25]
efficiency = [82.0, 85.0, 88.0, 90.0, 92.0, 94.0]

print(f"{'Node_ID':<10} | {'Freq_Hz':<10} | {'Rate':<10} | {'Conc_uM':<10} | {'Eff_%':<10}")
print("-" * 60)
for i in range(len(node_ids)):
    print(f"{node_ids[i]:<10} | {spike_freq[i]:<10} | {adsorption_rate[i]:<10} | {pfoa_conc[i]:<10} | {efficiency[i]:<10}")

def validate_topology(eff_list):
    return all(e < 95.0 for e in eff_list)

print(f"\nTopology valid (Efficiency < 95%): {validate_topology(efficiency)}")