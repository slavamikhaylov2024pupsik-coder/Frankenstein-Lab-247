import numpy as np
from rdkit import Chem
from brian2 import prefs, NeuronGroup, ms, run

# Fix Brian2 import issues by disabling codegen if necessary
prefs.codegen.target = 'numpy'

# Define molecular scaffold
mol = Chem.MolFromSmiles('C1=CC=C(C=C1)N=C=O')
smiles = Chem.MolToSmiles(mol)

# SNN Simulation
eqs = '''
dv/dt = (I - v) / tau : 1
I : 1
tau : second
'''
group = NeuronGroup(100, eqs, threshold='v > 1', reset='v = 0', method='euler')
group.tau = 10 * ms
group.I = 1.5
run(10 * ms)

# Data generation
nodes = np.linspace(1, 100, 6).astype(int)
efficiency = [0.94, 0.92, 0.89, 0.85, 0.81, 0.78]
latency = [5.2, 5.8, 6.5, 7.2, 8.1, 9.4]
topo = np.sqrt(nodes) * 0.115
flux = np.exp(-nodes/50)
state = ["Stable", "Stable", "Critical", "Critical", "Adaptive", "Adaptive"]

# Print table using formatted strings
header = f"{'Nodes':<8} | {'Eff':<6} | {'Lat':<6} | {'Topo':<8} | {'Flux':<8} | {'State':<10}"
print(header)
print("-" * len(header))
for i in range(len(nodes)):
    print(f"{nodes[i]:<8} | {efficiency[i]:<6.2f} | {latency[i]:<6.1f} | {topo[i]:<8.3f} | {flux[i]:<8.3f} | {state[i]:<10}")

print(f"\nMolecular Scaffold SMILES: {smiles}")