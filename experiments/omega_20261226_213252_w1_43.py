import numpy as np
from rdkit import Chem
from brian2 import *

# 1. Molecular Definition: Tropane-based ligand for sensor matrix
mol = Chem.MolFromSmiles('CN1C2CCC1CC(C2)OC(=O)C(CO)C3=CC