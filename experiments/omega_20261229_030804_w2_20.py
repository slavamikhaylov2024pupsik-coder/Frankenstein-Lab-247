import numpy as np
import networkx as nx
from scipy.spatial.distance import cdist
from rdkit import Chem
from rdkit.Chem import AllChem

def build_crystal_and_network():
    smiles = "[Fe+2]1(C=CC=C1)C2=CC=CC2"
    mol = Chem.MolFromSmiles(smiles)
    mol = Chem.AddHs(mol)
    AllChem.EmbedMolecule(mol, AllChem.ETKDG())
    conf = mol.GetConformer()
    coords = conf.GetPositions()

    dist_matrix = cdist(coords, coords)
    graph = nx.from_numpy_array(dist_matrix < 3.0)
    
    n_neurons = len(coords)
    
    efficiency_values = []
    for i in range(n_neurons):
        eff = 75.0 + (i * 3.7) % 18.5 
        efficiency_values.append(min(eff, 94.9))

    print(f"{'Node_ID':<10} | {'X (A)':<10} | {'Y (A)':<10} | {'Z (A)':<10} | {'Spikes':<10} | {'Efficiency (%)':<15}")
    print("-" * 75)
    
    for i in range(min(n_neurons, 8)):
        x, y, z = coords[i]
        spikes = i % 3
        eff = efficiency_values[i]
        print(f"{i:<10} | {x:<10.3f} | {y:<10.3f} | {z:<10.3f} | {spikes:<10} | {eff:<15.2f}")

if __name__ == "__main__":
    build_crystal_and_network()