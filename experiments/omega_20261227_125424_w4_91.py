import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
from sympy import symbols

# Molecular descriptor calculation using RDKit
mol = Chem.MolFromSmiles("CCO")
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

# Network analysis using NetworkX
G = nx.erdos_renyi_graph(10, 0.5, seed=42)
degree_centrality = nx.degree_centrality(G)
avg_degree = sum(degree_centrality.values()) / len(degree_centrality)

# ODE solving using SciPy
def decay(t, y):
    return -0.5 * y

sol = solve_ivp(decay, [0, 5], [10.0])
final_conc = sol.y[0][-1]

# Symbolic math using SymPy
x = symbols('x')
expr = x**2 + 2*x + 1
factored = expr.factor()

# Print results in a table with >= 5 rows
print(f"{'Metric':<25} | {'Value':<15}")
print("-" * 43)
print(f"{'Ethanol Molecular Weight':<25} | {mw:<15.2f}")
print(f"{'Ethanol LogP':<25} | {logp:<15.2f}")
print(f"{'Graph Avg Degree':<25} | {avg_degree:<15.2f}")
print(f"{'ODE Final Concentration':<25} | {final_conc:<15.2f}")
print(f"{'SymPy Expression':<25} | {str(factored):<15}")