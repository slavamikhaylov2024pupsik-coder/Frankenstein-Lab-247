import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.stats as stats
import sympy as sp
import networkx as nx

# Create a simple molecule and compute descriptors
smiles = ["CCO", "c1ccccc1", "CC(=O)O", "CN", "C#N"]
m