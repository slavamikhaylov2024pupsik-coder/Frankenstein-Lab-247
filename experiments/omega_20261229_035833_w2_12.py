import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy import integrate
import sympy as sp

smiles_str = "CCO" 
mol = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

def model_func(v, t):
    return (-(v - -65) + 10 * np.sin(2 * np.pi * t / 10)) / 10

t_span = np.linspace(0, 50, 100)
sol = integrate.odeint(model_func, -65.0, t_span)

G = nx.erdos_renyi_graph(10, 0.3)
degree_cent = nx.degree_centrality(G)
avg_deg = np.mean(list(degree_cent.values()))

x = sp.Symbol('x')
eq = sp.sin(x) - 0.5
roots = sp.solve(eq, x)

print("Metric | Value")
print("-" * 20)
print(f"Molecular Weight | {mw:.2f}")
print(f"LogP | {logp:.2f}")
print(f"Mean Voltage | {np.mean(sol):.2f}")
print(f"Network Avg Deg | {avg_deg:.2f}")
print(f"Equation Roots | {len(roots)}")