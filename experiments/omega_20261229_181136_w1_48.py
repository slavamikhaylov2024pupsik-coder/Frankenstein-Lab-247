import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

EFFICIENCY_LIMIT = 0.95
BASE_MOL = Chem.MolFromSmiles('C1=CC=C(C=C1)N=C2C=CC(=NC2)C3=CC=CC=C3') 
mw = Descriptors.MolWt(BASE_MOL)

def simulate_system(e_in):
    start_scope()