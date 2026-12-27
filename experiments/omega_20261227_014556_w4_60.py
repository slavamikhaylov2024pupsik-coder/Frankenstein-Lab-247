import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import odeint

smiles_list = ["CCO", "c1ccccc1", "CC(=O)OC1=CC=CC=C1C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O"]
names = ["Ethanol", "Benzene", "Aspirin", "Caffeine", "Ibuprofen"]

def model(y, t):
    dydt = -0.5 * y
    return dydt

t = np.linspace(0, 2, 5)
y0 = [10.0]
sol = odeint(model, y0, t)

print(f"{'Molecule':<12} | {'MW (g/mol)':<10} | {'LogP':<6} | {'Sim Conc':<8}")
print("-" * 46)

for name, smi in zip(names, smiles_list):
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    conc = sol[0][0]
    print(f"{name:<12} | {mw:<10.2f} | {logp:<6.2f} | {conc:<8.2f}")