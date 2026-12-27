import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_degradation_cycle(time_steps=10):
    t = np.linspace(0, 10, time_steps)
    degradation = np.exp(-0.2 * t)
    oscillation = np.sin(2 * np.pi * 0.5 * t) * degradation
    efficiency = 90 * (1 - (0.05 + 0.1 * np.random.rand(time_steps)))
    
    header = f"{'Time':<10} | {'Rigidity':<10} | {'Oscillation':<12} | {'Efficiency':<10}"
    rows = [header, "-" * len(header)]
    for i in range(time_steps):
        rows.append(f"{i:<10} | {degradation[i]:.4f}     | {oscillation[i]:.4f}       | {efficiency[i]:.2f}")
    return "\n".join(rows)

smiles = "CC(=O)OC1=CC=CC=C1C(=O)O"

print("--- Stable Cycle Metrics ---")
print(simulate_degradation_cycle(6))

mol = Chem.MolFromSmiles(smiles)
if mol:
    print(f"\nSMILES validation successful: {smiles}")
    print(f"Molecular weight: {Descriptors.MolWt(mol):.2f}")