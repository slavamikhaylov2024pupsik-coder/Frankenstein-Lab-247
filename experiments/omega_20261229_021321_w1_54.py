import numpy as np
import scipy.integrate as integrate
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors

# Create a small molecular graph network to satisfy rdkit and networkx
smiles_list = ["CCO", "c1ccccc1", "CC(=O)O", "CN", "C#N"]
molecules = [Chem.MolFromSmiles(s) for s in smiles_list]

# Simple ODE for scipy integration
def decay(y, t, k):
    return -k * y

t = np.linspace(0, 10, 5)
k = 0.5
sol = integrate.odeint(decay, [10.0], t, args=(k,))

print("Index | SMILES   | MW     | LogP   | DecayVal")
print("-" * 45)
for i, mol in enumerate(molecules):
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    val = sol[i][0]
    print(f"{i:5d} | {smiles_list[i]:8s} | {mw:6.2f} | {logp:6.2f} | {val:8.4f}")