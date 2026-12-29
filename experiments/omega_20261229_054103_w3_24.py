import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkt_mw = None # bypass brian2 namespace conflict if needed, use pure numpy/networkx/scipy/rdkit
from rdkit.Chem import Descriptors

# 1. Molecular Topology Validation
smiles_list = [
    "CC(=O)OC1=CC=CC=C1C(=O)O", # Aspirin-analog core
    "c1ccccc1",                  # Benzene ring anchor
    "CCO",                       # Ethanol solvent/linker
    "CCN(CC)CC",                 # Tertiary amine modulator
    "CC(=O)N"                    # Acetamide polar node
]

molecular_weights = []
for smi in smiles_list:
    mol = Chem.MolFromSmiles(smi)
    molecular_weights.append(Descriptors.Mol