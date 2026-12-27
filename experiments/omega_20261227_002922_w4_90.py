import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.signal import find_peaks

# 1. Molecular & Material validation (LiNbO3 unit and Altermagnetic domain wall moiety SMILES)
smiles_list = ["O=[Li]O[Nb]=O