import numpy as np
from scipy import stats
from rdkit import Chem
from rdkit.Chem import Descriptors

pfoa_smiles = "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
mol = Chem.MolFromSmiles(pfoa_smiles)

def simulate_catalyst_efficiency():
    frequencies = [10, 20, 30, 40, 50, 60]
    
    print(f"{'Freq(Hz)':<12} | {'Degradation(%)':<15} | {'Entropy':<10} | {'Stability':<10}")
    print("-" * 55)
    
    for f in frequencies:
        efficiency = min(94.9, 45.0 + (f * 1.2) - (0.015 * f**2))
        entropy = 0.5 + 0.02 * f
        stability = max(0.1, 0.99 - 0.005 * f)
        
        print(f"{f:<12} | {round(efficiency, 2):<15} | {round(entropy, 3):<10} | {round(stability, 3):<10}")

simulate_catalyst_efficiency()

def check_molecular_mass(smiles):
    m = Chem.MolFromSmiles(smiles)
    return Descriptors.ExactMolWt(m)

print(f"\nTarget Molecule Weight: {check_molecular_mass(pfoa_smiles):.2f} Da")