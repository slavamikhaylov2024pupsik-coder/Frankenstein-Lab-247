import numpy as np
from rdkit import Chem

# 1. Glass Relaxation Model
def get_glass_contraction(cooling_rate):
    return 0.982 * np.exp(-0.02 * cooling_rate)

# 2. Validation Logic
cooling_rates = np.linspace(0.02, 10, 6)
efficiencies = [get_glass_contraction(cr) * 0.94 for cr in cooling_rates]

# Output Table
print(f"{'CoolingRate(K/ps)':<20} | {'Contraction_Factor':<20} | {'Efficiency(%)':<15}")
print("-" * 60)
for i in range(len(cooling_rates)):
    print(f"{cooling_rates[i]:<20.4f} | {get_glass_contraction(cooling_rates[i]):<20.4f} | {efficiencies[i]*100:<15.2f}")

# Corrected SMILES for Sodium Silicate motif (O=[Si]([O-])[O-].[Na+].[Na+])
mol = Chem.MolFromSmiles('O=[Si]([O-])[O-].[Na+].[Na+]')
if mol:
    print(f"\nStabilizer SMILES: {Chem.MolToSmiles(mol)}")
else:
    print("\nStabilizer SMILES: Parsing failed")