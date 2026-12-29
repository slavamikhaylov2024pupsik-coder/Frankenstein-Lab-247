import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import solve_ivp

# 1. Molecular Validation (RDKit)
pfoa_smiles = "C(=O)(C(C(C(C(C(C