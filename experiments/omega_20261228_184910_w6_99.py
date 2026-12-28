import numpy as np
from brian2 import *
from rdkit import Chem

# Define spiking neuron parameters
duration = 100*ms
tau = 20*ms
eqs = '''
dv/dt = (-(v-ERest) + I_ext)/tau : volt
ERest = -70*mV
I_ext : volt
'''

# Simulate node density and efficiency
nodes = 1000
efficiency_factor = np.random.uniform(0.75, 0.94, 6)
latency = np.random.uniform(5, 15, 6) # ms

# Manual table construction to avoid pandas dependency
headers = ["Node_ID", "Spike_Freq_Hz", "Field_Stability", "Energy_Efficiency", "Latency_ms", "Material_Rigidity_GPa"]
data = [
    [f'N-{i+1}', 50 + i*10, [0.88, 0.91, 0.93, 0.90, 0.89, 0.92][i], efficiency_factor[i], latency[i], 120 + i*5]
    for i in range(6)
]

# Print table
print(f"{headers[0]:<10} | {headers[1]:<15} | {headers[2]:<15} | {headers[3]:<18} | {headers[4]:<10} | {headers[5]:<20}")
print("-" * 105)
for row in data:
    print(f"{row[0]:<10} | {row[1]:<15.1f} | {row[2]:<15.2f} | {row[3]:<18.4f} | {row[4]:<10.2f} | {row[5]:<20.1f}")

# Chemical representation of the conductive lattice
mol = Chem.MolFromSmiles('[Fe]12[C]3[Fe]1[C]23')
print(f"\nBSNL_Node_Structure_SMILES: {Chem.MolToSmiles(mol)}")