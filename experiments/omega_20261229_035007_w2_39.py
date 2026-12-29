import numpy as np
from scipy.integrate import odeint
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import prefs
prefs.codegen.target = 'numpy'
from brian2 import *

# 1. Molecular & Physicochemical Modeling (RDKit & NumPy)
smiles_list = [
    "C(=C)(C)C", # Polystyrene monomer unit segment
    "C(=O)(C(F)(F)F)O", # Trifluoroacetic acid analog (PFAS component)
    "C1=CC=C2C(=C1)C=CC3=CC=CC=C32" # Phenanthrene (PAH model)
]

mols = [Chem.MolFromSmiles(s) for s in smiles_list]
mw_data = [