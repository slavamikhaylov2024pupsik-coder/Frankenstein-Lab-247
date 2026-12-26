import numpy as np
import brian2
from brian2 import NeuronGroup, ms
from rdkit import Chem

# Simulation of Photonic Tensor Train Accuracy with Noise
def simulate_photonic_accuracy(n_layers, base_accuracy):
    noise = np.random.normal(0, 0.025, n_layers)
    accuracy = base_accuracy - np.sum(np.abs(noise))
    return max(0.65, min(0.949, accuracy))

# Setup Spiking Neural Architecture (Brian2)
# Using explicit namespace to avoid import conflicts
n_neurons = 100
tau = 10 * ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(n_neurons, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = 'rand()'

# Data generation
layers = [2, 4, 8, 16, 32, 64]
header = ["Layers", "Accuracy", "Power_mW", "Stability", "Status"]
rows = []

for l in layers:
    acc = simulate_photonic_accuracy(l, 0.98)
    power_draw = 1.2 * l
    stability = 100 - (l * 0.5)
    rows.append([l, f"{acc:.4f}", f"{power_draw:.1f}", f"{stability:.1f}", "Active"])

# Print table manually
print(f"{header[0]:<8} | {header[1]:<10} | {header[2]:<10} | {header[3]:<10} | {header[4]:<10}")
print("-" * 60)
for row in rows:
    print(f"{row[0]:<8} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10} | {row[4]:<10}")

# Chemical representation
mol = Chem.MolFromSmiles('O=[Si]=O')
print(f"\nSubstrate SMILES: {Chem.MolToSmiles(mol)}")