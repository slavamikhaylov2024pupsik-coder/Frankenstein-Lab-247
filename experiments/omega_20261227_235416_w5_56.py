import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Molecular Property Check (RDKit) - fixed SMILES
smiles_huperzine