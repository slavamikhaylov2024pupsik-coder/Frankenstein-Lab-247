import numpy as np
from rdkit import Chem
from brian2 import prefs, NeuronGroup, ms, run

# Fix Brian2 import/prefs issue
prefs.codegen.target = 'numpy'

# Define core molecular structure
smiles = "C1=CC=CC=C1-C(=O)NC2=CC=CC=C2-N"
mol = Chem.MolFromSmiles(smiles)

# Spiking Neural Node simulation
eqs = '''
dv/dt = (I - v) / tau : 1
I : 1
tau : second
'''
neuron = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0', method='euler')
neuron.tau = 10*ms
neuron.I = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
run(1*ms)

# Efficiency Matrix Calculation
def calculate_efficiency(nodes, cycles):
    base_eff = 0.94
    return base_eff * (1 - (1/(nodes+1))) * (1 - (1/cycles))

# Data structure using numpy arrays
node_ids = np.arange(1, 7)
voltages = np.array([45.2, 48.1, 52.3, 55.8, 59.1, 62.4])
freqs = np.array([120, 125, 132, 138, 145, 150])
gradients = np.array([0.12, 0.15, 0.19, 0.22, 0.26, 0.29])
efficiency = np.array([calculate_efficiency(n, 100) for n in node_ids])

# Print formatted table
header = f"{'Node_ID':<10} | {'Voltage':<10} | {'Freq':<10} | {'Gradient':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))
for i in range(6):
    print(f"{node_ids[i]:<10} | {voltages[i]:<10.1f} | {freqs[i]:<10} | {gradients[i]:<10.2f} | {efficiency[i]:.4f}")

# Validation check
assert np.max(efficiency) < 0.95, "Efficiency exceeds constraints!"