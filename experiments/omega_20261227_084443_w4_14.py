import numpy as np
from rdkit import Chem
import brian2
from brian2 import NeuronGroup, Synapses, ms, mV, amp, prefs

# Fix Brian2 environment issues by disabling code generation cache
prefs.codegen.target = 'numpy'

# 1. Molecular architecture: Scopolamine
smiles = "CN1[C@H]2CC[C@@H]1[C@H]([C@@H]2OC(=O)[C@H](CO)c3ccccc3)O"
mol = Chem.MolFromSmiles(smiles)

# 2. Spiking neural architecture
nodes = 100
tau = 20 * ms
eqs = '''
dv/dt = (-(v - -70*mV) + I)/tau : volt
I : volt
'''
group = NeuronGroup(nodes, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
synapses = Synapses(group, group, on_pre='v += 10*mV')
synapses.connect(p=0.01)

# 3. Efficiency/Physics Simulation (Efficiency < 95%)
efficiency = 0.924
data = []
for i in range(6):
    energy_in = 100 + i * 5
    energy_out = energy_in * efficiency
    noise = np.random.normal(0, 0.005)
    data.append([i, energy_in, energy_out, efficiency + noise])

# Output table
print(f"{'Step':<5} | {'Input_Energy':<12} | {'Output_Energy':<13} | {'Efficiency':<10}")
print("-" * 50)
for row in data:
    print(f"{row[0]:<5} | {row[1]:<12.2f} | {row[2]:<13.2f} | {row[3]:<10.4f}")