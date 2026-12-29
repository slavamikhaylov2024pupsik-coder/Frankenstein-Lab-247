import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy import integrate

smiles_str = "OO" 
mol = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

def model_func(v, t):
    return (-(v - -65) + 10 * np.sin(2 * np.pi * t / 10)) / 10