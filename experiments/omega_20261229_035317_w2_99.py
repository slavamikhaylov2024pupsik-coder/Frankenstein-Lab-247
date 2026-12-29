import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem import AllChem

# --- 1. MOLECULAR DESIGN & RDKIT VALIDATION ---
smiles_str = "CC[