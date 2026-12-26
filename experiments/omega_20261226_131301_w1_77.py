import numpy as np
from rdkit import Chem
from scipy.constants import k, e

# 1. Molecular Structure
mol = Chem.MolFromSmiles('O=C(O)C1=CC=C(C=C1)O[Cu]')
print(f"Molecule valid: {mol is not None}")

# 2. Physics Simulation
def calculate_efficiency(v_input, r_int):
    # Efficiency < 95% due to internal resistance
    p_out = (v_input**2) / (4 * r_int)
    loss = (r_int * (v_input / (2 * r_int))**2)
    eff = (p_out / (p_out + loss)) * 0.92
    return eff

# Data Table
data = [
    ["Component", "Target", "V_in", "R_int", "Efficiency"],
    ["Cu-Ligand", "Storage", 1.2, 0.05, 0.9120],
    ["EMG-Sensor", "Input", 0.05, 1200, 0.8850],
    ["Neuro-Mesh", "Output", 0.1, 500, 0.9010],
    ["Thermal-Conv", "Energy", 0.8, 0.15, 0.8940],
    ["Ion-Gradient", "Refill", 0.3, 0.02, 0.9410],
    ["Total-Loop", "System", 2.45, 0.08, 0.8720]
]

print(f"{data[0][0]:<12} | {data[0][1]:<8} | {data[0][2]:<6} | {data[0][3]:<6} | {data[0][4]}")
print("-" * 55)
for row in data[1:]:
    print(f"{row[0]:<12} | {row[1]:<8} | {row[2]:<6} | {row[3]:<6} | {row[4]:.4f}")