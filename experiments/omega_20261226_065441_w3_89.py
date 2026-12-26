import numpy as np
from rdkit import Chem
import networkx as nx

def calculate_efficiency(strain_val, thickness_ratio):
    k = 0.55
    eff = 1.0 - np.exp(-k * strain_val / (thickness_ratio + 0.05))
    return min(eff * 100, 94.5)

strains = [0.01, 0.02, 0.05, 0.08, 0.12, 0.15]
ratios = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

print(f"{'Strain':<10} | {'Ratio':<10} | {'Efficiency (%)':<15}")
print("-" * 40)
for s, r in zip(strains, ratios):
    val = calculate_efficiency(s, r)
    print(f"{s:<10} | {r:<10} | {round(val, 2):<15}")

mol_smiles = "C1=CC=CC=C1" 
mol = Chem.MolFromSmiles(mol_smiles)
print(f"\nValidated SMILES structure: {Chem.MolToSmiles(mol)}")

G = nx.erdos_renyi_graph(10, 0.5, seed=42)
print(f"\nNetworkX graph initialized with {G.number_of_nodes()} nodes.")