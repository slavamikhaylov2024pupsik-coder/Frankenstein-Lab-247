import numpy as np
from rdkit import Chem
from scipy.optimize import minimize
import networkx as nx

# 1. Define PFOA-like molecule and network
pfoa_smiles = "FC(F)(F)