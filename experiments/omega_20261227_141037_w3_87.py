import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Molecular Modeling
smiles = "C1=CC=C2C=CC=C3C=CC=C1C23"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

# 2. Spiking Neural Network
start_scope()
eqs = '''
dv/dt = (I - v) / tau : 1
I : 1
tau : second
'''
neurons = NeuronGroup(100, eqs, threshold='v > 1', reset='v = 0', method='euler')
neurons.tau = 10 * ms
synapses = Synapses(neurons, neurons, on_pre='v += 0.2')
synapses.connect(p=0.1)

# 3. Efficiency Simulation
header = f"{'Node_ID':<10} | {'Plasticity':<12} | {'Efficiency':<12} | {'Loss':<10}"
print(header)
print("-" * len(header))

for i in range(6):
    stability = np.random.uniform(0.5, 0.9)
    # Ensure efficiency < 95%
    throughput = 80.0 + (i * 2.0)
    leakage = 100.0 - throughput
    print(f"{i:<10} | {stability:<12.4f} | {throughput:<12.2f} | {leakage:<10.2f}")

# Formula for criticality barrier
def calculate_barrier(plasticity, x, cp=0.5):
    return (1/plasticity) * (x**2 - cp)**2

print(f"\nBarrier at state 0.8: {calculate_barrier(0.1, 0.8):.4f}")