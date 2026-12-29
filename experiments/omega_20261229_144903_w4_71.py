import numpy as np
from rdkit import Chem

def calculate_efficiency(cycles):
    base_loss = 0.08
    degradation_rate = 0.002
    efficiency = 0.94 - (degradation_rate * np.sqrt(cycles)) - base_loss
    return max(0.65, min(0.94, efficiency))

data = []
for i in range(1, 7):
    cycles = i * 1000
    eff = calculate_efficiency(cycles)
    data.append([cycles, f"{eff:.4f}", f"{1 - eff:.4f}"])

header = f"{'Cycle_Count':<15} {'Structural_Integrity':<22} {'Entropy_Loss'}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row[0]:<15} {row[1]:<22} {row[2]}")

monomer_smiles = "C[Si](C)(O[Si](C)(C)O)O[Si](C)(C)C"
mol = Chem.MolFromSmiles(monomer_smiles)
print(f"\nCore Monomer SMILES: {monomer_smiles} (Valid RDKit Mol: {mol is not None})")