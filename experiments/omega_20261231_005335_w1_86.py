import numpy as np
import scipy.signal as signal
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Molecular & Material Verification (RDKit)
# SMILES of the self-degrading/self-healing conductive polymer repeating unit (Polyaniline-graphene hybrid)
smiles_unit = "c1ccc(Nc2ccc(N)cc2)cc1"
mol = Chem.MolFromSmiles(smiles_unit)
mw = Descriptors.ExactMolWt(mol)
logp = Descriptors.MolLogP(mol)
print(f"[RDKit] Monomer MW: {mw:.2f}, LogP: {logp:.2f}")

#