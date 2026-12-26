import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy import signal

smiles_list = ["CCO", "c1ccccc1", "CC(=O)OC1=CC=CC=C1C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O"]
G = nx.erdos_renyi_graph(5, 0.5, seed=42)
degrees = dict(G.degree())

print(f"{'Index':<6}{'SMILES':<30}{'MW':<10}{'Degree':<8}{'Filter':<8}")
for i, smi in enumerate(smiles_list):
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(mol)
    deg = degrees.get(i, 0)
    filt = "Pass" if mw < 300 else "Check"
    print(f"{i:<6}{smi:<30}{mw:<10.2f}{deg:<8}{filt:<8}")

t = np.linspace(0, 1, 10)
sig = signal.square(2 * np.pi * 5 * t)