import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

smiles = "CC1=C(C(CCC1)C(C)C)C"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

def simulate_filtration(porosity, flux, ligand_density):
    base_efficiency = 0.85
    entropy_loss = 0.05 * (1 - porosity)
    ligand_boost = (ligand_density * 0.00001) / mw
    return (base_efficiency - entropy_loss + ligand_boost)

header = f"{'Porosity':<10} | {'Flux':<10} | {'Density':<10} | {'Efficiency %':<12}"
print(header)
print("-" * len(header))

for p in np.linspace(0.65, 0.90, 6):
    eff = simulate_filtration(p, 10, 500)
    print(f"{p:<10.2f} | {10:<10} | {500:<10} | {eff*100:<12.2f}")

import networkx as nx
G = nx.erdos_renyi_graph(10, 0.5)
print(f"\nNetworkX_Nodes: {len(G.nodes)}")