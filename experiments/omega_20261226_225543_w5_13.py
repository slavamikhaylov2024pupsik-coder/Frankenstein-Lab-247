import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.constants as const
import sympy as sp

smiles_str = "C#CP"
mol = Chem.MolFromSmiles(smiles_str)
if mol is None:
    mol = Chem.MolFromSmiles("CC")
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

G = nx.erdos_renyi_graph(10, 0.5, seed=42)
degrees = dict(G.degree())

x = sp.Symbol('x')
eq = sp.sin(x) - x / 2
roots = sp.nsolve(eq, 1.0)

results = []
for i in range(7):
    node_id = i
    deg = degrees.get(node_id, 1)
    strain = float(mw * logp * deg * const.pi)
    time_val = float(roots) * (i + 1)
    results.append((node_id, deg, round(strain, 4), round(time_val, 4)))

print(f"{'Node':<6}{'Degree':<8}{'Strain':<12}{'ZadehTime':<12}")
print("-" * 38)
for row in results:
    print(f"{row[0]:<6}{row[1]:<8}{row[2]:<12}{row[3]:<12}")