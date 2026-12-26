import sys
import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Molecular Validation (Archaea-inspired lipid analogue)
smiles = "CC(C)CC(C)CC(C)CC(C)CCOP(=O)(O)OCC(O)CO"
mol = Chem.MolFromSmiles(smiles)

if mol:
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    tpsa = Descriptors.TPSA(mol)
    hbd = Descriptors.NumHDonors(mol)
    hba = Descriptors.NumHAcceptors(mol)
    
    # 2. Network Simulation (Lipid bilayer connectivity)
    G = nx.erdos_renyi_graph(n=10, p=0.3, seed=42)
    centrality = nx.degree_centrality(G)
    
    # 3. Data Output
    data = [
        ["Property", "Value"],
        ["MolWt", f"{mw:.2f}"],
        ["LogP", f"{logp:.2f}"],
        ["TPSA", f"{tpsa:.2f}"],
        ["H-Donors", str(hbd)],
        ["H-Acceptors", str(hba)],
        ["Avg-Degree", f"{np.mean(list(centrality.values())):.2f}"]
    ]
    
    for row in data:
        print(f"{row[0]:<15} | {row[1]:<10}")
else:
    print("Invalid SMILES string provided.")