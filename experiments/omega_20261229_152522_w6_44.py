import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import sympy as sp
import networkx as nx
from scipy.optimize import minimize

# Molecular representation of the electrolyte interface (LGPS-like)
mol = Chem.MolFromSmiles("S