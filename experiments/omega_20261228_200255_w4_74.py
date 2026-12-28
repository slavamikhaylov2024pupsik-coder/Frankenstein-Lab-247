import numpy as np
from rdkit import Chem

def calculate_efficiency(cycles):
    loss_factor = 0.18
    base_efficiency = 1.0 - loss_factor
    data = []
    
    for i in range(1, cycles + 1):
        eff = (base_efficiency * (1 - 0.05 * np.sin(i))) * 100
        modulus = 10**9 if i % 2 == 0 else 10**5
        state = "Rigid" if i % 2 == 0 else "Fluid"
        data.append([i, round(eff, 2), modulus, state])
    
    return data

results = calculate_efficiency(6)

print(f"{'Cycle':<10} | {'Efficiency (%)':<15} | {'Modulus (Pa)':<15} | {'State':<10}")
print("-" * 60)
for row in results:
    print(f"{row[0]:<10} | {row[1]:<15} | {row[2]:<15} | {row[3]:<10}")

smiles = "O=C(CC)C1=CC=C(N=NC2=CC=C(O)C=C2)C=C1"
mol = Chem.MolFromSmiles(smiles)
if mol:
    print(f"\nMolecule Validated: {smiles}")