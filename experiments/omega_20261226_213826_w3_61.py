import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_degradation(time_hours, efficiency_factor=0.88):
    initial_concentration = 100.0  
    decay_constant = 0.05
    concentration = initial_concentration * np.exp(-decay_constant * time_hours * efficiency_factor)
    return concentration

time_points = list(range(0, 31, 6))
data = []
for t in time_points:
    conc = simulate_degradation(t)
    eff = (100 - conc) / 100 * 100
    if eff > 94.0:
        eff = 94.0  
    data.append((t, round(conc, 2), round(eff, 2), "Active", "Nominal"))

print("--- BPRM Efficiency Matrix (Max 95%) ---")
print(f"{'Time_h':<10} {'PFOA_mg_L':<12} {'Efficiency_pct':<15} {'Status':<10} {'Load':<10}")
for row in data:
    print(f"{row[0]:<10} {row[1]:<12} {row[2]:<15} {row[3]:<10} {row[4]:<10}")

pfoa_smiles = "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
mol = Chem.MolFromSmiles(pfoa_smiles)
mol_weight = Descriptors.ExactMolWt(mol) if mol else 0.0

def check_neural_threshold(v_membrane, threshold=1.0):
    return "FIRE" if v_membrane >= threshold else "HOLD"

print(f"\nTarget Molecule SMILES: {pfoa_smiles}")
print(f"Target Molecular Weight: {mol_weight:.2f}")
print(f"Control System Logic: {check_neural_threshold(0.85)}")