import numpy as np
from rdkit import Chem
from scipy.optimize import minimize

pfoa_smiles = "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
mol = Chem.MolFromSmiles(pfoa_smiles)

atoms = [atom.GetSymbol() for atom in mol.GetAtoms()]
atomic_weights = [atom.GetMass() for atom in mol.GetAtoms()]
total_mw = sum(atomic_weights)

def binding_energy_model(x):
    return np.sum((x - 2.5)**2) + 1.2

res = minimize(binding_energy_model, [1.0, 2.0], method='Nelder-Mead')

print(f"{'Atom Index':<12} | {'Symbol':<8} | {'Mass (g/mol)':<14} | {'Total MW':<10}")
print("-" * 52)
for i, (sym, mw) in enumerate(zip(atoms[:5], atomic_weights[:5])):
    print(f"{i:<12} | {sym:<8} | {mw:<14.2f} | {total_mw:<10.2f}")