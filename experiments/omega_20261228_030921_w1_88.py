import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx

smiles_p3ht = "Cc1sc(-c2ccccc2)c1" 
smiles_cbpn = "c1cc2ccc3ccc4ccc5ccc1c2c3c45" 
mol_p3ht = Chem.MolFromSmiles(smiles_p3ht)
mol_cbpn = Chem.MolFromSmiles(smiles_cbpn)

mw_p3ht = Descriptors.ExactMolWt(mol_p3ht)
mw_cbpn = Descriptors.ExactMolWt(mol_cbpn)

def obmrc_dynamics(t, y, efficiency_factor):
    pfas, biomass, power = y
    k_deg = 0.045 * efficiency_factor
    mu_max = 0.12
    k_gen = 1.5