import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_hko_oscillator(cycles=6):
    header = ["Cycle", "Integrity_S", "Degradation_D", "Energy_J", "Efficiency", "Gain"]
    
    print(f"{header[0]:<8} {header[1]:<12} {header[2]:<15} {header[3]:<10} {header[4]:<12} {header[5]:<8}")
    print("-" * 70)

    S = 1.0
    for i in range(1, cycles + 1):
        D = 0.05 * i  
        P = 0.945 - (D * 0.15) 
        S = S - (D * 0.02)
        
        energy_extraction = 0.85 * (1 - S)
        adaptive_gain = 1.0 / (1 - P)
        
        print(f"{i:<8} {round(S, 4):<12} {round(D, 4):<15} {round(energy_extraction, 4):<10} {round(P, 4):<12} {round(adaptive_gain, 2):<8}")

simulate_hko_oscillator(6)

smiles_raw = "O[Si](O)(O)O[Si](O)(O)O[Si](O)(O)CCO"
mol = Chem.MolFromSmiles(smiles_raw)
if mol:
    canonical_smiles = Chem.MolToSmiles(mol)
    print(f"\nSMILES (Canonical): {canonical_smiles}")
    print(f"Molecular Weight: {round(Descriptors.ExactMolWt(mol), 4)}")
else:
    print(f"\nSMILES: {smiles_raw}")