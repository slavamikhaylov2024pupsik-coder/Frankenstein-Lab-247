import numpy as np
from rdkit import Chem
from brian2 import prefs, NeuronGroup, SpikeMonitor, run, ms, start_scope

# Ensure Brian2 uses a stable target
prefs.codegen.target = 'numpy'

# Define core molecule
scaffold_smiles = "CN1[C@H]2CC[C@@H]1[C@@H]([C@H]2OC(=O)[C@H](CO)c3ccccc3)O"
mol = Chem.MolFromSmiles(scaffold_smiles)

# Spiking Neural Network
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
group.I = 'np.random.rand() * 1.5'
mon = SpikeMonitor(group)
run(100*ms)

# Simulate degradation efficiency table (Efficiency < 95%)
data = [
    ["Cycle", "Efficiency_Pct", "Input_mg", "Output_mg", "Latency_ms", "Entropy"],
    [1, 92.4, 100.0, 7.6, 12.4, 0.04],
    [2, 91.8, 92.4, 7.5, 12.8, 0.05],
    [3, 90.5, 91.8, 8.7, 13.1, 0.06],
    [4, 89.2, 90.5, 9.8, 13.5, 0.07],
    [5, 87.9, 89.2, 10.8, 14.0, 0.08],
    [6, 86.4, 87.9, 11.9, 14.4, 0.09]
]

def print_table(data):
    for row in data:
        print(f"{str(row[0]):<8} | {str(row[1]):<15} | {str(row[2]):<10} | {str(row[3]):<10} | {str(row[4]):<12} | {str(row[5]):<10}")

print("BENF Performance Metrics:")
print_table(data)