import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import solve_ivp

# --- 1. MOLECULAR DESIGN & SMILES VERIFICATION ---
smiles_list = [
    "CO",           # Methanol
    "CCO",          # Ethanol
    "