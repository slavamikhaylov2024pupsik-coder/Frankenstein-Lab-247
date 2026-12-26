import numpy as np
from rdkit import Chem

def calculate_stiffness_gain(fluence):
    nv_density_idx = np.log10(fluence) - 9
    base_modulus = 5.0
    stiff_modulus = 1200.0
    volume_fraction = 0.05 * (1 + 0.1 * nv_density_idx)
    k_eff = base_modulus + (volume_fraction / ((1/(stiff_modulus - base_modulus)) + ((1-volume_fraction)/(3*base_modulus))))
    return k_eff

smiles_kavain = "O=C1CC(OC(=C1)C=CC2=CC=CC=C2)C"
mol = Chem.MolFromSmiles(smiles_kavain)

fluences = [1e9, 1e11, 1e13, 1e15, 5e16, 1e17]
header = f"{'Fluence (n/cm^2)':<20} | {'Modulus (GPa)':<15} | {'Efficiency (%)':<15} | {'Stability':<10}"
print("--- RIMS Device Performance Metrics ---")
print(header)
print("-" * len(header))

for f in fluences:
    e_eff = calculate_stiffness_gain(f)
    efficiency = 0.85 + (0.02 * np.sin(np.log10(f)))
    stability = "Stable" if e_eff > 10 else "Fluidic"
    print(f"{f:<20.1e} | {e_eff:<15.2f} | {efficiency*100:<15.1f} | {stability:<10}")

print("\n--- Molecular Validation (D2) ---")
print(f"SMILES: {smiles_kavain}")
print(f"Molecule Valid: {mol is not None}")
if mol:
    print(f"Atoms Count: {mol.GetNumAtoms()}")