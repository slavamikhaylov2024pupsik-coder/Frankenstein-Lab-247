import numpy as np
from rdkit import Chem
from scipy import integrate
import sympy as sp
import networkx as nx

# 1. Molecular scaffold using RDKit
smiles = "CC(=O)NC1=CC=C(C=C1)O"
mol = Chem.MolFromSmiles(smiles)
mw = Chem.Descriptors.MolWt(mol)

# 2. Network topology using NetworkX
G = nx.erdos_renyi_graph(6, 0.5)

# 3. Physics Simulation Data (Manual table formatting)
headers = ["Node_ID", "Topology_11D", "Spike_Rate", "Efficiency_Pct", "Temp_K"]
data = [
    [1, 0.11, 120, 92.8, 305],
    [2, 0.22, 125, 91.5, 308],
    [3, 0.33, 132, 90.2, 312],
    [4, 0.44, 140, 89.1, 315],
    [5, 0.55, 148, 88.4, 3