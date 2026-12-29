import numpy as np
import networkx as nx
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors

def system_ode(y, t):
    return -0.5 * y

t = np.linspace(0, 1, 5)
solution = odeint(system_ode, [1.0], t)

mols = [Chem.MolFromSmiles("CCO"), Chem.MolFromSmiles("c1ccccc1"), Chem.MolFromSmiles("CC"), Chem.MolFromSmiles("O"), Chem.MolFromSmiles("C")]
data = []

for i, mol in enumerate(mols):
    mw = Descriptors.MolWt(mol)
    val = solution[i][0]
    data.append((i, mw, val))

print(f"{'Index':<6}{'MolWt':<10}{'Value':<10}")
for row in data:
    print(f"{row[0]:<6}{row[1]:<10.2f}{row[2]:<10.4f}")