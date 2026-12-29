import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem import AllChem

smiles_list = ["CCO", "c1ccccc1", "CC(=O)OC1=CC=CC=C1C(=O)O", "CN1C(=O)N(C)C(=O)C1=N", "CC(=O)N"]
names = ["Ethanol", "Benzene", "Aspirin", "Caffeine", "Acetamide"]

results = []
for smi in smiles_list:
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    results.append([smi, f"{mw:.2f}", f"{logp:.2f}"])

def model(y, t):
    dydt = -0.5 * y
    return dydt

t = np.linspace(0, 10, 5)
y0 = [1.0]
sol = odeint(model, y0, t)

print("SMILES | MolWt | LogP")
print("-" * 30)
for row in results:
    print(f"{row[0]} | {row[1]} | {row[2]}")