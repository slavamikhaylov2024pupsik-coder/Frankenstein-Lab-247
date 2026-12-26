import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

voltage_range = np.linspace(0, 5, 10)
efficiency = 0.92 - (0.01 * voltage_range)

data = {
    'Voltage_V': voltage_range,
    'Phase_Shift_Rad': 2.2 * (voltage_range / 5),
    'Bifurcation_Prob': [0.12, 0.18, 0.25, 0.35, 0.50, 0.65, 0.78, 0.88, 0.93, 0.94],
    'System_Efficiency': efficiency,
    'Interaction_Latency_ms': [12.5, 11.2, 10.1, 9.5, 8.8, 8.2, 7.9, 7.5, 7.2, 7.1]
}

print(f"{'Voltage (V)':<12} {'Phase (rad)':<15} {'Bifurcation':<15} {'Efficiency':<15} {'Latency (ms)':<15}")
for i in range(len(voltage_range)):
    print(f"{data['Voltage_V'][i]:<12.2f} {data['Phase_Shift_Rad'][i]:<15.2f} {data['Bifurcation_Prob'][i]:<15.2f} {data['System_Efficiency'][i]:<15.2f} {data['Interaction_Latency_ms'][i]:<15.2f}")

mol = Chem.MolFromSmiles('CCO')
if mol:
    mw = Descriptors.MolWt(mol)
    print(f"\nMolecular Scaffold Weight: {mw} g/mol")