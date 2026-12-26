import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.optimize import minimize

# Define molecule SMILES (Quinoid-derivative for neuro-interface)
mol_smiles = "O=C1C=CC(=O)C=C1"
mol = Chem.MolFromSmiles(mol_smiles)

# Calculate molecular descriptors
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)
hbd = Descriptors.NumHDonors(mol)
hba = Descriptors.NumHAcceptors(mol)
tpsa = Descriptors.TPSA(mol)

# Optimization objective: Target specific LogP
def objective(x):
    return (x[0] - 2.0)**2

res = minimize(objective, [logp], method='Nelder-Mead')

# Print metrics table
print(f"{'Metric':<15} | {'Value':<10}")
print("-" * 28)
print(f"{'Mol Weight':<15} | {mw:<10.2f}")
print(f"{'LogP':<15} | {logp:<10.2f}")
print(f"{'H-Donors':<15} | {hbd:<10}")
print(f"{'H-Acceptors':<15} | {hba:<10}")
print(f"{'TPSA':<15} | {tpsa:<10.2f}")
print(f"{'Opt Result':<15} | {res.fun:<10.4f}")