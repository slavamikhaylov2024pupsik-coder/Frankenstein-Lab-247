import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import sympy as sp
import networkx as nx

# 1. Chemical validation of the reactive interface (Aged Polystyrene + PFOA surrogate)
ps_smiles = "CC(C1=CC=CC=C1)CC(C(=O)O)C2=CC=CC=C2"
p