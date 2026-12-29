import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
from sympy import symbols, diff

# 1. Molecular & Field Topology Initialization using RDKit & Sympy
smiles_list = [
    "C1=CC=