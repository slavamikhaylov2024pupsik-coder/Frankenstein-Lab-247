import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy import stats
import sympy as sp

smiles_list = ["CCO", "c1ccccc1", "CC(=O)O", "CN", "C#N", "CC",