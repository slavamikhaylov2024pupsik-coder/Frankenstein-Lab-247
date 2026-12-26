import numpy as np
import scipy.constants as const
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
import sympy as sp

# 1. Molecular & Material Properties (RDKit SMILES validation)
smiles_list = ["CCCCCCCc1ccsc1", "c1ccccc1", "CCO", "CC(=O)O", "CCN"]
molecules = [Chem.MolFromSmiles(s) for s in smiles_list]

data = []
for i, mol in enumerate(molecules):
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    tpsa = Descriptors.TPSA(mol)
    data.append([i+1, smiles_list[i], round(mw, 2), round(logp, 2), round(tpsa, 2)])

# 2. Network & Graph Simulation (NetworkX)
G = nx.erdos_renyi_graph(10, 0.5, seed=42)
centrality = nx.degree_centrality(G)

# 3. Mathematical modeling (Sympy & Scipy)
x = sp.Symbol('x')
expr = sp.sin(x) * sp.exp(-x/10.0)
f = sp.lambdify(x, expr, 'numpy')

x_vals = np.linspace(0, 5, 5)
y_vals = f(x_vals)

# 4. Print Table (>= 5 rows)
print(f"{'ID':<4} | {'SMILES':<15} | {'MolWt':<8} | {'LogP':<6} | {'TPSA':<6}")
print("-" * 55)
for row in data:
    print(f"{row[0]:<4} | {row[1]:<15} | {row[2]:<8} | {row[3]:<6} | {row[4]:<6}")