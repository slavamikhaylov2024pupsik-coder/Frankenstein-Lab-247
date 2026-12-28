import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.constants as const

smiles_list = ["CCO", "c1ccccc1", "CC(=O)O", "CN", "C#N", "CO"]
molecules = [Chem.MolFromSmiles(s) for s in smiles_list]

print(f"{'Index':<6}{'Formula':<12}{'MW':<10}{'LogP':<10}{'Energy(eV)':<12}")
print("-" * 50)

G = nx.complete_graph(len(smiles_list))
adjacency_matrix = nx.to_numpy_array(G)

for i, mol in enumerate(molecules):
    if mol:
        formula = Chem.MolToSmiles(mol)
        mw = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)
        energy = mw * const.physical_constants['atomic mass constant energy equivalent in MeV'][0] * 1e6
        print(f"{i:<6}{formula:<12}{mw:<10.2f}{logp:<10.2f}{energy:<12.2f}")

print("-" * 50)
print(f"Graph nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}")