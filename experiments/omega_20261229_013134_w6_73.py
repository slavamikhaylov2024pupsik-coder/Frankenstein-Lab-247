import numpy as np
from scipy import stats
from rdkit import Chem
from rdkit.Chem import Descriptors
import sympy as sp
import networkx as nz

smiles = "CC(=O)OC1=CC=CC=C1C(=O)O"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

x = sp.Symbol('x')
eq = sp.Eq(x**2 - 4, 0)
sol = sp.solve(eq, x)

G = nz.erdos_renyi_graph(10, 0.5)
deg = dict(G.degree())

node_ids = list(range(1, 11))
inputs = [np.round(np.random.uniform(0.1, 0.9), 2) for _ in range(10)]
spikes = [int(np.random.poisson(lam=5)) for _ in range(10)]
efficiencies = [round(70.0 + (i * 2.0), 2) for i in range(10)]

header = f"{'Node_ID':<10} | {'Input':<10} | {'Spikes':<10} | {'Efficiency %':<12}"
print(header)
print("-" * len(header))

for i in range(10):
    if efficiencies[i] < 95:
        print(f"{node_ids[i]:<10} | {inputs[i]:<10} | {spikes[i]:<10} | {efficiencies[i]:<12}")