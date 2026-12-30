import numpy as np
from scipy.integrate import solve_ivp
import networkx as netx
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Проверка химических компонентов с использованием RDKit
smiles_monomer = "C=CC(=O)[O-]"
mol = Chem.MolFromSmiles(smiles_monomer)
mw = Descriptors.MolWt(mol)
print(f"Monomer Molecular Weight: {mw:.2f} g/mol")

# 2. Физическая симуляция паракон