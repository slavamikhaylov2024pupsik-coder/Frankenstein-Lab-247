import numpy as np
from scipy import signal
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx

smiles_list = ["CCO", "c1ccccc1", "CC(=O)OC1=CC=CC=C1C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O"]
names = ["Ethanol", "Benzene", "Aspirin", "Caffeine", "Ibuprofen"]

print(f"{'Compound':<12} | {'MW':<8} | {'LogP':<6} | {'Degree':<8} | 'Signal Peak'")
print("-" * 55)

for name, smi in zip(names, smiles_list):
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    
    G = nx.erdos_renyi_graph(10, 0.3, seed=42)
    avg_deg = np.mean([d for n, d in G.degree()])
    
    t = np.linspace(0, 1, 100)
    sig = signal.square(2 * np.pi * 5 * t)
    peak = np.max(sig)
    
    print(f"{name:<12} | {mw:<8.2f} | {logp:<6.2f} | {avg_deg:<8.1f} | {peak}")