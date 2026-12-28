import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_chiral_reactor():
    angles = np.linspace(0, 45, 6)
    efficiencies = 0.94 - (0.05 * np.sin(np.radians(angles)))
    
    print(f"{'Angle(deg)':<15} | {'Flux(W/cm2)':<15} | {'Efficiency(%)':<15}")
    print("-" * 50)
    for i in range(len(angles)):
        print(f"{angles[i]:<15.2f} | {1.2 + i*0.1:<15.2f} | {efficiencies[i]*100:<15.2f}")

simulate_chiral_reactor()

smiles_catalyst = "C(C(C(C(C(=O)O)(F)F)(F)F)(F)F)(F)F" 
mol = Chem.MolFromSmiles(smiles_catalyst)
mw = Descriptors.MolWt(mol)
print(f"\nTarget Molecule SMILES: {smiles_catalyst}")
print(f"Molecular Weight: {mw:.2f}")