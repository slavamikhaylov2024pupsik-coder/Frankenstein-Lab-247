import numpy as np
from scipy import signal
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Molecular scaffold
mol = Chem.MolFromSmiles('C1=CC=C(C=C1)C2=CC=CC=C2')
mw = Descriptors