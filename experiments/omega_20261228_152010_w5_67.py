import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import odeint
import networkx as nx
import sympy as sp

smi = "CC(=O)OC1=CC=CC=C1C(=O)O"
mol = Chem.MolFromSmiles(smi)
mw = Descriptors.MolWt(mol)

G = nx.erdos_renyi_graph(10, 0.5, seed=42)
centrality = nx.degree_centrality(G)

def calculate_efficiency(t):
    base_eff = 0.94
    decay = 0.001 * t
    return base_eff - decay

times = np.arange(0, 6)
effs = [calculate_efficiency(t) for t in times]
soc = [0.92, 0.91, 0.90, 0.89, 0.88, 0.87]
syn = [0, 1, 0, 2, 1, 3]

header = f"{'Cycle_ID':<10} | {'SoC':<8} | {'Syn_Reset':<10} | {'Mol_Wt':<8} | {'Efficiency':<10}"
print(