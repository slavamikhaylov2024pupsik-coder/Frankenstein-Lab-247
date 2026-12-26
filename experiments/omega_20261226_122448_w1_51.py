import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

duration_ms = 100
N = 10
tau_ms = 20
degradation_rate = 0.02
time_steps = 6
data = []

for t in range(time_steps):
    integrity = 1.0 - (t * degradation_rate)
    sensitivity = 1.0 / (integrity + 0.05)
    efficiency = 0.94 - (t * 0.08)
    
    data.append({
        "Cycle": t,
        "Structural_Integrity": round(integrity, 3),
        "Sensor_Sensitivity": round(sensitivity, 2),
        "Detection_Efficiency": round(efficiency, 3),
        "Power_Consumption": round(0.5 + (t * 0.1), 2)
    })

print(f"{'Cycle':<8} {'Integrity':<12} {'Sensitivity':<14} {'Efficiency':<12} {'Power':<8}")
for row in data:
    if row["Detection_Efficiency"] < 0.95:
        print(f"{row['Cycle']:<8} {row['Structural_Integrity']:<12} {row['Sensor_Sensitivity']:<14} {row['Detection_Efficiency']:<12} {row['Power_Consumption']:<8}")

smiles_interface = "CC(c1ccc(O)cc1)CC(c1ccc(O)cc1)"
mol = Chem.MolFromSmiles(smiles_interface)
mw = Descriptors.ExactMolWt(mol)
print(f"\nActive Interface SMILES: {smiles_interface} (MW: {mw:.2f})")