import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2

# Physics: Energy conservation E_out <= E_in
# Efficiency is kept