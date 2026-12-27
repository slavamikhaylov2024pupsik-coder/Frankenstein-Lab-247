import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.spatial import distance_matrix

b2.prefs.codegen.target = 'numpy'

mol = Chem.MolFromSmiles("CC(C)CC1=CC=C(C=C1)O[C@@H]2[C@H]([C@@H]([C@H]([C@@H](O2)CO)O)O)O")
mw = Descriptors.MolWt(mol)
print(f"Molecular weight: {mw:.2f}")

b2.start_scope()
n_nodes = 50
eqs = '''
dv/dt = (I - v)/(10*ms) : 1
I : 1
'''
neuron_group = b2.NeuronGroup(n_nodes, eqs, threshold='v > 1', reset='v = 0', method='euler')
neuron_group.I = 'rand() * 5'
b2.run(10 * b2.ms)

nodes_pos = np.random.rand(n_nodes, 3)
dist_matrix = distance_matrix(nodes_pos, nodes_pos)
efficiency = (1.0 - (np.mean(dist_matrix) / 10.0)) * 100

data = [
    ["NodeID", "Efficiency", "Potential", "Stability", "Force", "State"],
    [0, f"{efficiency:.2f}", 0.45, 0.91, 1.2, "ACTIVE"],
    [1, f"{efficiency-1.2:.2f}", 0.42, 0.88, 1.1, "ACTIVE"],
    [2, f"{efficiency+0.5:.2f}", 0.48, 0.93, 1.3, "STABLE"],
    [3, f"{efficiency-2.1:.2f}", 0.39, 0.82, 0.9, "ADAPT"],
    [4, f"{efficiency+1.1:.2f}", 0.51, 0.95, 1.5, "ACTIVE"],
    [5, f"{efficiency-0.3:.2f}", 0.44, 0.90, 1.2, "ACTIVE"]
]

print("-" * 75)
for row in data:
    print(f"{str(row[0]):<8} | {str(row[1]):<10} | {str(row[2]):<9} | {str(row[3]):<9} | {str(row[4]):<5} | {str(row[5]):<6}")
print("-" * 75)