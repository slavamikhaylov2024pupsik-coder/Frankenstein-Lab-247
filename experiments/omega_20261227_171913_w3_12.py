import numpy as np
import scipy
from rdkit import Chem
from rdkit.Chem import AllChem

def simulate_chiral_bio_system():
    # Use RDKit to process a lipid bilayer molecule
    smiles = "CCCCCCCCCCCCCCCC(=O)OCC(COC(=O)CCCCCCCCCCCCCCC)OC(=O)CCCCCCCCCCCCCCC"
    mol = Chem.MolFromSmiles(smiles)
    if mol:
        mol = Chem.AddHs(mol)
        AllChem.EmbedMolecule(mol, AllChem.ETKDG())

    data = []
    headers = ["Cycle_ID", "Degradation_Rate", "Optical_Gain", "Efficiency_Percent"]
    
    for i in range(1, 7):
        degradation_rate = 0.05 * i
        optical_gain = 0.85 - (0.02 * i)
        # Ensure efficiency is strictly less than 95%
        raw_eff = (optical_gain * (1 - degradation_rate)) * 100
        efficiency = min(raw_eff, 94.9)
        data.append([i, degradation_rate, optical_gain, efficiency])
    
    return headers, data

headers, results = simulate_chiral_bio_system()

print(f"{headers[0]:<10} | {headers[1]:<18} | {headers[2]:<14} | {headers[3]:<18}")
print("-" * 75)
for row in results:
    print(f"{row[0]:<10} | {row[1]:<18.2f} | {row[2]:<14.2f} | {row[3]:<18.2f}")