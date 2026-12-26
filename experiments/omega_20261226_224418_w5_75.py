import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import odeint

# 1. Проверка молекулярных свойств полимерного блока с дисульфидной связью (D1)
smiles_repeating_unit = "O=C(NCCSSCCNC=O)NCC1CCCC1"
mol = Chem.MolFromSmiles(smiles_repeating_unit)
mw = Descriptors.MolWt