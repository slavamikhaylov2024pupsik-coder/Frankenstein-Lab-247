import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx
import sympy as sp

smiles_vincristine = "CN1C2CCC3(C1CC(C2)(C(=O)OC)O)C4=C(C5=C(NC4=C3)C=CC=C5)OC(=O)C"
mol = Chem.MolFromSmiles(smiles_vincristine)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

x, t = sp.symbols('x t')
expr = sp.sin(x) * sp.exp(-t)

G = nx.erdos_renyi_graph(10, 0.4, seed=42)
for u, v in G.edges():
    G[u][v]['weight'] = np.random.uniform(0.1, 0.9)

efficiency_matrix = []
for i in range(8):
    deg_rate = 0.05 * (i + 1)
    eff = 94.5 - (deg_rate * 12.3) + (np.sin(i) * 1.5)
    power_output = 120.0 * (1.0 - deg_rate)
    entropy_gen = 2.3 * deg_rate
    stiffness = 1500.0 * np.exp(-deg_rate)
    fluidity = 1.0 - (stiffness / 1500.0)
    efficiency_matrix.append([i, deg_rate, eff, power_output, entropy_gen, stiffness, fluidity])

arr = np.array(efficiency_matrix)

print("Cycle | Deg_Rate | Eff(%) | Power(mW) | Entropy | Stiffness(MPa) | Fluidity")
print("-" * 75)
for row in arr:
    print(f"{int(row[0]):5d} | {row[1]:8.2f} | {row[2]:6.2f} | {row[3]:9.2f} | {row[4]:7.2f} | {row[5]:14.2f} | {row[6]:8.2f}")