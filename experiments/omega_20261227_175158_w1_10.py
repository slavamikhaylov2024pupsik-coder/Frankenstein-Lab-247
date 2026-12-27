import numpy as np
from scipy import integrate
from rdkit import Chem
from rdkit.Chem import Descriptors

smiles = "C1=CC=C(C=C1)C=CC2=CC=CC=C2"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

def system_ode(y, t, k):
    return -k * y

data = []
for i in range(6):
    deg = 0.15 + (i * 0.05)
    t = np.linspace(0, 10, 50)
    sol = integrate.odeint(system_ode, 100.0, t, args=(deg,))
    final_val = sol[-1, 0]
    eff = (final_val / 100.0) * 85.0
    data.append([i, deg, mw, eff])

print("Index | Degradation | MolWeight | Efficiency(%)")
print("-" * 45)
for row in data:
    print(f"{row[0]:>5} | {row[1]:>11.2f} | {row[2]:>9.2f} | {row[3]:>13.2f}")