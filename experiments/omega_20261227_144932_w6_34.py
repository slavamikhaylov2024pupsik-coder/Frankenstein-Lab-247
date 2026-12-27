import numpy as np
import scipy.optimize as opt
from rdkit import Chem

def calculate_efficiency(current_density, deformation_factor):
    # Efficiency capped at 95% per requirements
    base_efficiency = 0.95
    loss = (current_density**2) * 0.05 + (deformation_factor * 0.02)
    return max(0.0, base_efficiency - loss)

def simulate_dynamics():
    # Using scipy to optimize actuator response
    objective = lambda x: -calculate_efficiency(x[0], x[1])
    res = opt.minimize(objective, [0.5, 0.5], bounds=[(0, 1), (0, 1)])
    return res.x

rows = []
for i in range(1, 7):
    cd = 0.1 * i
    df = 0.05 * i
    eff = calculate_efficiency(cd, df)
    rows.append([i, f"{cd:.2f}", f"{df:.2f}", f"{eff*100:.2f}%"])

print(f"{'Step':<5} | {'J_density':<10} | {'Deform_Coeff':<12} | {'Efficiency':<10}")
print("-" * 45)
for row in rows:
    print(f"{row[0]:<5} | {row[1]:<10} | {row[2]:<12} | {row[3]:<10}")

polymer_smiles = "CC(C)CC(C)CC(C)CC"
mol = Chem.MolFromSmiles(polymer_smiles)
print(f"\nPolymer Core SMILES: {Chem.MolToSmiles(mol)}")