import numpy as np
from rdkit import Chem
from scipy import stats
import sympy as sp
import networkx as nz

smiles = "CCOc1ccc(cc1)C(=O)NCC2CCN(CC2)C"
mol = Chem.MolFromSmiles(smiles)

G = nz.erdos_renyi_graph(6, 0.5)
x, y = sp.symbols('x y')
eq = sp.Eq(x + y, 10)

data = {
    "Node_ID": range(1, 7),
    "Sync_Efficiency_%": [92.4, 88.2, 91.5, 89.9, 87.6, 90.1],
    "Spike_Freq_Hz