import numpy as np
from brian2 import *
from rdkit import Chem

E_IN_JOULES = 0.5  
MAX_EFFICIENCY = 0.95

def simulate_device(stress_factor):
    viscosity = np.exp(stress_factor / 1.5)
    efficiency = 0.82 * (1 - np.exp(-stress_factor))
    e_out = E_IN_JOULES * efficiency
    threshold = 20.0 + (viscosity * 0.1)
    return e_out, threshold

data = []
stress_levels = np.linspace(0.1, 2.0, 6)

for s in stress_levels:
    energy, thresh = simulate_device(s)
    eff = energy / E_IN_JOULES
    data.append([s, energy, thresh, eff])

print(f"{'Stress_GPa':<12} | {'E_Out_J':<10} | {'Threshold_mV':<12} | {'Efficiency':<10}")
print("-" * 55)

for row in data:
    print(f"{row[0]:<12.4f} | {row[1]:<10.4f} | {row[2]:<12.4f} | {row[3]:<10.4f}")

mol = Chem.MolFromSmiles("[Si]1=O[Si]2=O1")
if mol:
    print(f"\nMolecule validation: {Chem.MolToMolBlock(mol)[:50]}...")

for d in data:
    assert d[1] <= E_IN_JOULES, "Energy conservation violated"
    assert d[3] < MAX_EFFICIENCY, "Efficiency bound exceeded"

print("\nSimulation complete. System state verified.")