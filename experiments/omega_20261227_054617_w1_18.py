import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors

def run_ontological_simulation():
    smiles_list = ["C=C", "c1ccccc1", "CC(=O)OC1=CC=CC=C1C(=O)O"]
    mols = [Chem.MolFromSmiles(s) for s in smiles_list]
    mw_vals = [Descriptors.MolWt(m) for m in mols]
    
    np.random.seed(42)
    voltages = np.random.rand(6) * 1.2
    spike_counts = np.random.randint(1, 5, size=6)
    
    G = nx.erdos_renyi_graph(n=6, p=0.6, seed=42)
    pos = nx.spring_layout(G, dim=3, seed=42)
    
    efficiencies = []
    for node in G.nodes():
        eff = 92.5 - (node * 0.5) + (np.mean(voltages) * 1.0)
        efficiencies.append(min(eff, 94.9))
        
    print("Node_ID | 3D_Coord_X | 3D_Coord_Y | 3D_Coord_Z | Molecular_MW | Spike_Count | Efficiency(%)")
    print("-" * 75)
    for i in range(6):
        coord = pos[i]
        mw = mw_vals[i % len(mw_vals)]
        spikes = spike_counts[i]
        eff = efficiencies[i]
        print(f"{i:7d} | {coord[0]:10.4f} | {coord[1]:10.4f} | {coord[2]:10.4f} | {mw:12.2f} | {spikes:11d} | {eff:13.2f}")

if __name__ == "__main__":
    run_ontological_simulation()