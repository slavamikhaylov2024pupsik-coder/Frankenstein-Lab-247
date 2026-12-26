import numpy as np
from rdkit import Chem

def calculate_system_efficiency(degradation_rate, synthesis_rate):
    theoretical_max = 1.0
    loss = (degradation_rate * 0.12) + (synthesis_rate * 0.05)
    return (theoretical_max - loss) * 100

data = []
for deg in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]:
    eff = calculate_system_efficiency(deg, 0.05)
    data.append({
        "Degradation": deg,
        "Stability": 1.0 - deg,
        "Energy_J": deg * 150.5,
        "Efficiency": round(eff, 2),
        "Firing_Hz": 20 + (deg * 50),
        "Integrity": "Fluid" if deg > 0.3 else "Rigid"
    })

header = f"{'Degradation':<12} | {'Stability':<10} | {'Energy_J':<10} | {'Efficiency':<10} | {'Firing_Hz':<10} | {'Integrity':<10}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row['Degradation']:<12} | {row['Stability']:<10.2f} | {row['Energy_J']:<10.2f} | {row['Efficiency']:<10.2f} | {row['Firing_Hz']:<10.1f} | {row['Integrity']:<10}")

smiles_scaffold = "CN1CCC2=C(C1)C=CC(=C2)O" 
mol = Chem.MolFromSmiles(smiles_scaffold)
print(f"\nCore Molecular Scaffold: {smiles_scaffold} (Valid: {mol is not None})")