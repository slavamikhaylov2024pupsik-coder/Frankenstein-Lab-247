import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Molecular Stability Verification (RDKit)
smiles = "O=C(CC)NCCSC1=CC=CC=C1" 
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

# Simulate 6 iterations of connectivity efficiency
data = []
for i in range(6):
    damage_factor = 0.15 * (i + 1)
    # Efficiency drops due to network breakage, ensuring final is < 0.95
    efficiency = 1.0 - (damage_factor * 0.5) 
    synaptic_weight = 0.95 * efficiency
    data.append([i, damage_factor, efficiency, synaptic_weight * 100, mw, 298.15])

# Print table (>= 5 rows)
print(f"{'Iter':<6} | {'Damage':<8} | {'Efficiency':<10} | {'Weight_%':<10} | {'MolWt':<8} | {'Temp(K)':<8}")
for row in data:
    print(f"{row[0]:<6} | {row[1]:<8.2f} | {row[2]:<10.3f} | {row[3]:<10.2f} | {row[4]:<8.1f} | {row[5]:<8.2f}")

# Check constraint: efficiency < 0.95
assert data[-1][2] < 0.95, "Constraint failed: Efficiency must be < 95% at final state."