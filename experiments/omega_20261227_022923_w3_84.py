import numpy as np
import scipy.constants as const
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx

smiles_list = ['CCO', 'c1ccccc1', 'CC(=O)O', 'CCN', 'CN']
mols = [Chem.MolFromSmiles(s) for s in smiles_list]
mw = [Descriptors.MolWt(m) for m in mols]
logp = [Descriptors.MolLogP(m) for m in mols]

G = nx.erdos_renyi_graph(5, 0.5, seed=42)
degrees = [d for n, d in G.degree()]

print("Molecule\tMW\tLogP\tDegree\tConst_Val")
for i in range(5):
    c_val = const.c
    print(f"Mol_{i+1}\t{mw[i]:.2f}\t{logp[i]:.2f}\t{degrees[i]}\t{c_val:.1e}")