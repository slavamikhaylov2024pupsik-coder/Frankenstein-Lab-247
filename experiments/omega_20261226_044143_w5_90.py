import numpy as np
from rdkit import Chem
import scipy.stats as stats

def simulate_neml_efficiency(noise_level, twist_angle):
    stress_variance = 0.05 * (1.0 / twist_angle)
    efficiency = 0.94 - (noise_level * 0.01) - (stress_variance * 0.2)
    return max(0, min(0.94, efficiency))

twist_angles = [1.1, 1.2, 1.3, 1.4, 1.5, 1.6]
noise_floors = [15.0, 12.0, 10.0, 8.0, 7.0, 6.0]
elastic_moduli = [120.5, 118.2, 115.8, 112.1, 109.5, 105.2]
spike_ratios = [0.88, 0.91, 0.92, 0.93, 0.93, 0.94]
efficiencies = [simulate_neml_efficiency(n, t) for n, t in zip(noise_floors, twist_angles)]

header = f"{'Angle':<8} | {'Noise':<8} | {'Modulus':<8} | {'Sync':<8} | {'Eff':<8}"
print(header)
print("-" * len(header))
for i in range(len(twist_angles)):
    print(f"{twist_angles[i]:<8.1f} | {noise_floors[i]:<8.1f} | {elastic_moduli[i]:<8.1f} | {spike_ratios[i]:<8.2f} | {efficiencies[i]:<8.4f}")

smiles_interface = "C1=CC=C(C=C1)C(=O)NCC2=CC=C(C=C2)C(=O)O"
mol = Chem.MolFromSmiles(smiles_interface)
if mol:
    print(f"\nInterface Stabilizer Molecule (SMILES): {Chem.MolToSmiles(mol)}")