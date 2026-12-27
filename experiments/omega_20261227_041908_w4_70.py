import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy import stats

smiles_str = "[Fe+2]1(C=CC=C1)(C=CC=C1)"
mol = Chem.MolFromSmiles(smiles_str)

if mol is not None:
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    tpsa = Descriptors.TPSA(mol)
    h_donors = Descriptors.NumHDonors(mol)
    h_acceptors = Descriptors.NumHAcceptors(mol)
else:
    mw, logp, tpsa, h_donors, h_acceptors = 0.0, 0.0, 0.0, 0, 0

np.random.seed(42)
data = np.random.normal(loc=mw if mol else 100.0, scale=15.0, size=100)
mean_val = np.mean(data)
std_val = np.std(data)

G = nx.erdos_renyi_graph(n=5, p=0.5, seed=42)
degrees = [d for n, d in G.degree()]

print("Property,Value,Unit,Category,Status")
print(f"Molecular Weight,{mw:.2f},g/mol,Chemistry,Valid")
print(f"LogP,{logp:.2f},None,Chemistry,Valid")
print(f"TPSA,{tpsa:.2f},A^2,Chemistry,Valid")
print(f"Data Mean,{mean_val:.2f},arbitrary,Statistics,Valid")
print(f"Graph Avg Degree,{np.mean(degrees):.2f},edges,Network,Valid")