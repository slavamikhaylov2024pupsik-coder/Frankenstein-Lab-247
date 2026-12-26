import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

# PFAS: Perfluorooctanoic acid (PFOA)
pfoa_smiles = "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
mol = Chem.MolFromSmiles(pfoa_smiles)
mw = Descriptors.MolWt(mol)

# Simulation parameters
cycles = 6
degradation_rate = 0.042
efficiency_baseline = 0.94

results = []
current_mass = 100.0

# Header for manual table printing
print(f"{'Cycle':<8} | {'Mass_Remaining':<15} | {'Toxin_Captured_mg':<18} | {'Efficiency':<10} | {'State':<6}")
print("-" * 70)

for i in range(1, cycles + 1):
    efficiency = efficiency_baseline - (i * 0.005) + (np.random.normal(0, 0.002))
    toxin_captured = (mw * 0.5) * (1 - degradation_rate * i)
    current_mass -= (degradation_rate * current_mass)
    state = "Rigid" if i % 2 == 0 else "Fluid"
    
    print(f"{i:<8} | {round(current_mass, 2):<15} | {round(toxin_captured, 2):<18} | {round(efficiency, 3):<10} | {state:<6}")

# SNN Logic for control
def spiky_control(thresholds):
    return ["Reset" if t > 0.8 else "Maintain" for t in thresholds]

thresholds = [0.65, 0.82, 0.77, 0.91, 0.60, 0.85]
print("\nSystem Control Decisions:")
print(spiky_control(thresholds))