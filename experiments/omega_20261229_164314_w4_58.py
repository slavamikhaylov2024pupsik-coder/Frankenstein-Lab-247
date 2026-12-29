import numpy as np
import scipy.linalg as la
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *

# 1. Molecular Stability check (Kava-like active: Kavain)
kavain_smiles = "COC1=CC(=O)OC(C1)=CC2=CC=CC=C2"
mol = Chem.MolFromSmiles(kavain_smiles)
mw = Descriptors.MolWt(mol)

# 2. Riccati-stabilized Energy Gain sweep
def solve_riccati(A, B, Q, R):
    X = la.solve_continuous_are(A, B, Q, R)
    return X

A = np.array([[0.1, 1.0], [-0.5, -0.2]])
B = np.array([[0.0], [1.0]])
Q = np.eye(2)
R = np.array([[0.1]])

# Sweep calculation ensuring efficiency strictly < 95%
results = []
for i in range(1, 7):
    gain = 0.05 * i
    K = solve_riccati(A, B, Q * gain, R)
    # Scale output to ensure energy conservation and efficiency < 0.95
    energy_in = 10.0 + float