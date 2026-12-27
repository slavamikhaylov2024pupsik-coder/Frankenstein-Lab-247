import numpy as np
import scipy.stats as stats
from rdkit import Chem
from rdkit.Chem import Descriptors
import sys

# Молекулярный дизайн фитохимического стабилизатора
smiles_molecule = "CC1=C(C=C(C=C1)O)C2=NC=CC(=C2)O"
mol = Chem.MolFromSmiles(smiles_molecule)
mw = Descriptors.MolWt(mol)
logp