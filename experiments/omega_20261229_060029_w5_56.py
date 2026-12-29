import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
import pandas as pd
import sympy as sp
import networkx as nx

smiles_list = [
    "CCO", 
    "CC(=O)OC1=CC=CC=C1C(=O)O", 
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", 
    "c1ccccc1",
    "CCN(CC)CC"
]

mol_data = []
for i, s in enumerate(smiles_list):
    mol = Chem.MolFromSmiles(s)
    mw = Descriptors.MolWt(mol)
    tpsa = Descriptors.TPSA(mol)
    surface_participation = float(tpsa / (mw + 1.