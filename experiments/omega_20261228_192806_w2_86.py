import numpy as np
from scipy import integrate
from rdkit import Chem
from rdkit.Chem import Descriptors
import pandas as pd

# 1. Molecular scaffold simulation (RDKit)
smiles_list = ["CCO", "c1ccccc1", "CC(=O)OC1=CC=CC=C1C(=O)O", "CCN(CC)CC", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"]
data = []

for s in smiles_list:
    mol = Chem.MolFromSmiles(s)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    data.append([s[:10], mw, logp])

# 2. Dynamical system simulation (Scipy)
def system_dynamics(y, t):
    return -0.5 * y + np.sin(t)

t = np.linspace(0, 10, 5)
sol = integrate.odeint(system_dynamics, 1.0, t)

# 3. Formatting output
df = pd.DataFrame(data, columns=["Molecule", "MW", "LogP"])
df["Dynamics"] = sol.flatten()

print(f"{'Metric Table':^40}")
print("-" * 40)
print(df.to_string(index=False))
print("-" * 40)
print(f"Efficiency: {np.mean(sol) * 10:.2f}%")