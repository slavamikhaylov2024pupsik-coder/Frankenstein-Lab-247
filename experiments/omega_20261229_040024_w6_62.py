import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors

smiles = "CC(=O)NC1=CC=C(C=C1)O"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

def model(y, t):
    v, i_syn = y
    dvdt = (-(v + 70.0) + i_syn + 2.5) / 10.0
    disyndt = -i_syn / 2.0
    return [dvdt, disyndt]

t = np.linspace(0, 100, 6)
sol = odeint(model, [-70.0, 0.0], t)

print("Time\tV\tI_syn")
for i in