import numpy as np
import scipy.stats as stats
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx

# 1. Molecule verification (Phytochemical derivative)
smiles = "C1=CC(=C