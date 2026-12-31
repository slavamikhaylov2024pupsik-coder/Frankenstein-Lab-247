import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *

# 1. Molecular Validation (SMILES of functionalized repeat unit with POM catalyst anchor)
smiles_str = "OS(=O)(=O)c1ccc(Oc2ccc(S(=O)(=O)O)cc2)cc1" # SPEEK monomer analog
mol = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)
print