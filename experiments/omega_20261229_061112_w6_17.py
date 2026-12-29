import numpy as np
import scipy.optimize as opt
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors, AllChem
import sympy as sp

# 1. Molecular Validation (SMILES & NLO property estimation)
smiles_list = [
    "NC1=CC=C(C=C1)[N+](=O)[O-]",  # p-Nitroaniline derivative
    "O=C(C=CC1=CC=CC=C1)C2=CC=CC=C2", # Chalcone derivative
    "FC1=CC=C(C=C1)C=CC2=CC=CC=C2",   # Fluorinated stilbene
    "COC1=CC=C(C=C1)C=