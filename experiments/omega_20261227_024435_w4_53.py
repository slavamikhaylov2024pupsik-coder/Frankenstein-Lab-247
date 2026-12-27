import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import odeint

def system_dynamics(y, t):
    return -0.5 * y

t = np.linspace(0, 10, 5)
solution = odeint(system_dynamics, [1.0], t)

smiles = ["CCO", "c1ccccc1", "CC(=O)O", "CN", "C#N"]
print(f"{'SMILES':<10} | {'MW':<10} | {'OdeOut':<10}")
print("-" * 36)

for i, smi in enumerate(smiles):
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(mol)
    val = solution[i][0]
    print(f"{smi:<10} | {mw:<10.2f} | {val:<10.4f}")