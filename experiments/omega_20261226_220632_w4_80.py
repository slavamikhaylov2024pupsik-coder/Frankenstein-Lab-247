import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.signal
import networkx as nx

smiles_list = ["CCO", "c1ccccc1", "CC(=O)OC1=CC=CC=C1C(=O)O", "CCN(CC)CC", "CN1C=NC2=C1C(=N<span>C</span>2=O)N"]
names = ["Ethanol", "Benzene", "Aspirin", "Triethylamine", "Caffeine"]

G = nx.erdos_renyi_graph(5, 0.5, seed=42)
degrees = dict(G.degree())

results = []
for i, smi in enumerate(smiles_list):
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(mol) if mol else 0.0
    deg = degrees.get(i, 0)
    sig = scipy.signal.unit_impulse(5)[i]
    results.append((names[i], round(mw, 2), deg, sig))

print(f"{'Molecule':<15} | {'MolWt':<8} | {'Degree':<8} | {'Signal':<8}")
print("-" * 50)
for r in results:
    print(f"{r[0]:<15} | {r[1]:<8} | {r[2]:<8} | {r[3]:<8}")