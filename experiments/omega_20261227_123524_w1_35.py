import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

smiles_list = ["C(F)(F)(C(F)(F)C(=O)O)(F)", "c1ccc(cc1)C=O", "O=[Si]=O"]
cycle_steps = 6

def simulate_cycle_efficiency(cycles):
    base_eff = 0.98
    entropy_gain = 0.002
    return [base_eff - (i * entropy_gain) for i in range(cycles)]

efficiencies = simulate_cycle_efficiency(cycle_steps)
data = []

for i in range(cycle_steps):
    mol = Chem.MolFromSmiles(smiles_list[i % 3])
    mw = Descriptors.MolWt(mol)
    data.append([
        i + 1,
        round(0.1 * i, 2),
        round(efficiencies[i], 4),
        round(mw, 2),
        round(15.5 - (i * 0.5), 2),
        "STABLE" if efficiencies[i] > 0.90 else "DEGRADED"
    ])

header = ["Cycle", "Degradation", "Efficiency", "MW", "Thermal_W", "Status"]
print(f"{header[0]:<6} {header[1]:<12} {header[2]:<12} {header[3]:<8} {header[4]:<12} {header[5]:<10}")
for row in data:
    print(f"{row[0]:<6} {row[1]:<12} {row[2]:<12} {row[3]:<8} {row[4]:<12} {row[5]:<10}")

assert min(efficiencies) > 0.90, "System threshold breach"