import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import ode

smiles_list = ["CCO", "c1ccccc1", "CC(=O)OC1=CC=CC=C1C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O"]
names = ["Ethanol", "Benzene", "Aspirin", "Caffeine", "Ibuprofen"]

def decay(t, y):
    return -0.1 * y

r = ode(decay).set_integrator('vode', method='bdf')
r.set_initial_value([100.0], 0)

print(f"{'Compound':<12} | {'MW':<8} | {'LogP':<8} | {'Sim Conc'} ")
print("-" * 45)

for i, smi in enumerate(smiles_list):
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    
    if r.successful() and r.t < 5:
        r.integrate(r.t + 1)
        conc = r.y[0]
    else:
        conc = 0.0
        
    print(f"{names[i]:<12} | {mw:<8.2f} | {logp:<8.2f} | {conc:.2f}")