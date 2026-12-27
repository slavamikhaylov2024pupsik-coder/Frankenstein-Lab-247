import numpy as np
import networkx as nx
from scipy.spatial import distance_matrix
from rdkit import Chem
from rdkit.Chem import Descriptors
import sympy as sp

smiles = "FC(F)(F)C(F)(F)C(F)(F)C(F)(F)c1ccc(C#CC#Cc2ccc(C(F)(F)C(F)(F)C(F)(F)C(F)(F)F)cc2)cc1"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

x = sp.Symbol('x')
eq = sp.Eq(x**2 - 4, 0)
solutions = sp.solve(eq, x)
spike_count = len(solutions) * 25

G = nx.erdos_renyi_graph(50, 0.15, seed=42)
pos = nx.spring_layout(G, seed=42)
coords = np.array(list(pos.values()))
dist_mat = distance_matrix(coords, coords)
max_dist = np.max(dist_mat)

efficiency_base = 82.4
steps = [1, 2, 3, 4, 5, 6]
metrics_table = []

for s in steps:
    eff = efficiency_base + (s * 1.8) - (s * 0.1 * spike_count / 100.0)
    if eff > 94.9:
        eff = 94.5 
    metrics_table.append((s, round(mw, 2), round(logp, 2), spike_count, round(max_dist, 4), round(eff, 2)))

print("Step | Mol_MW | Mol_LogP | Spikes | Max_Dist | Efficiency_%")
print("-" * 60)
for row in metrics_table:
    print(f"{row[0]:<4} | {row[1]:<6} | {row[2]:<8} | {row[3]:<6} | {row[4]:<8} | {row[5]:<12}")