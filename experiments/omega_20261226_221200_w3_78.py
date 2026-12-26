import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy import stats

smiles_list = [
    "CC(=O)OC1=CC=