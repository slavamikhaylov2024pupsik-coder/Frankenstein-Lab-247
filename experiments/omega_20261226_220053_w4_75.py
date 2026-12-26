import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.stats import norm
import sympy as sp
import networkx as nx

smiles = "C1=CC=C(C=C1)"
mol = Chem.MolFromSmiles(smiles)

x = sp.Symbol('x')
expr = sp.sin(x) * sp.exp(x)
derivative = sp.diff(expr, x)

G = nx.erdos_renyi_graph(10, 0.5, seed=42)
degrees = [d for n, d in G.degree()]

data = [
    ("Molecule", smiles, f"MW: {Descriptors.MolWt(mol):.2f}"),
    ("Calculus", str(expr), f"Diff: {derivative}"),
    ("Network", "Erdos-Renyi", f"Avg Degree: {np.mean(degrees):.2f}"),
    ("Stats", "Normal Dist", f"PDF(0): {norm.pdf(0):.4f}"),
    ("NumPy", "Array Mean", f"Mean: {np.mean(np.array([1, 2, 3, 4, 5]))}")
]

print(f"{'Category':<15} | {'Input':<20} | {'Result':<20}")
print("-" * 61)
for cat, inp, res in data:
    print(f"{cat:<15} | {inp:<20} | {res:<20}")