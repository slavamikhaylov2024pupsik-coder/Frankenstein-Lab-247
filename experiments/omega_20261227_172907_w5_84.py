import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_degradation_system():
    steps = 100
    base_efficiency = 0.88
    
    data = []
    for t in range(steps):
        decay_rate = 0.05 * np.exp(-t/50)
        stability = (1.0 - decay_rate) * base_efficiency
        threshold = 20.0 + (decay_rate * 10)
        
        data.append([t, round(decay_rate, 4), round(stability, 4), round(threshold, 2)])
    
    subset = data[::15]
    
    header = f"{'Step':<10} | {'Decay_Flux':<12} | {'Stability':<12} | {'Threshold_mV':<12}"
    print(header)
    print("-" * len(header))
    for row in subset:
        print(f"{row[0]:<10} | {row[1]:<12} | {row[2]:<12} | {row[3]:<12}")

smiles_code = "O1C=C(C=C1)C2=C(C=C(S2)C(=O)O)"
mol = Chem.MolFromSmiles(smiles_code)
mw = Descriptors.MolWt(mol)

print(f"Target Molecule SMILES: {smiles_code}")
print(f"Calculated Molecular Weight: {mw:.2f}\n")
simulate_degradation_system()
print("\nChemical-neural interface simulation completed successfully.")