import numpy as np
import scipy.constants as const
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
from sympy import symbols, Matrix

# 1. Molecular Validation
mol = Chem.MolFromSmiles('CCO')
mw = Descriptors.MolWt(mol)

# 2. Network Topology
G = nx.erdos_renyi_graph(10, 0.3)
centrality = nx.degree_centrality(G)

# 3. Symbolic Math
x, y = symbols('x y')
M = Matrix([[x, 1], [0, y]])
det = M.det()

# 4. Physical Constants
k = const.k

# 5. Data Table Generation
data = [
    ["Metric", "Value"],
    ["Molecular Weight", f"{mw:.2f}"],
    ["Graph Nodes", str(G.number_of_nodes())],
    ["Determinant", str(det)],
    ["Boltzmann Const", f"{k:.2e}"]
]

print(f"{'Metric':<20} | {'Value':<15}")
print("-" * 35)
for row in data[1:]:
    print(f"{row[0]:<20} | {row[1]:<15}")