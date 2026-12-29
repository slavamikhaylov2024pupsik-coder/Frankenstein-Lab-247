import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import odeint
import networkx as nx

smiles_str = "C(C(=O)O)(C(C(F)(F)F)(F)F)