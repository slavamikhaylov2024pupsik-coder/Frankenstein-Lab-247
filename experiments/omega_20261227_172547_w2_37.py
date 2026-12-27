import numpy as np
from rdkit import Chem
from scipy import optimize

polymer_unit = "CC(C(=O)O)OC(=O)C"
mol = Chem.SmilesToMol(polymer_unit)

steps = 6
data = []
header = ["Cycle_Step", "Degradation_Rate", "Efficiency", "Power_mW", "Temp_K"]
print(f"{header[0]:<12} {header[1]:<18} {header[2]:<12} {header[3]:<12} {header[4]:<10}")

for i in range(steps):
    decay = 0.05 * (i + 1)
    pressure = (1.0 - decay) * 0.92  # Эффективность < 95%
    power = 15.0 + i * 2.5
    temp = 310 + i * 5
    data.append([i, decay, pressure, power, temp])
    print(f"{i:<12} {decay:<18.2f} {