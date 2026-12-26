import numpy as np
from rdkit import Chem

# Simulation of Degradation-Power Cycle
def calculate_efficiency(cycles):
    # Energy produced from bond cleavage vs entropy loss
    base_energy = 0.85
    degradation_factor = 0.12 * np.exp(-0.05 * cycles)
    return base_energy - degradation_factor

cycles = np.arange(1, 7)
efficiency = [calculate_efficiency(c) for c in cycles]
power_mw = [12.5 * e for e in efficiency]
ions_released = [10**(-3 + 0.2*c) for c in cycles]
deg_rate = [0.012, 0.015, 0.018, 0.021, 0.024, 0.027]
voltage = [1.2, 1.15, 1.12, 1.08, 1.05, 1.02]

# Print table using formatted strings instead of pandas
header = f"{'Cycle':<8} | {'Deg_Rate':<10} | {'Voltage':<8} | {'Eff':<8} | {'Power':<8} | {'Flux':<8}"
print(header)
print("-" * len(header))
for i in range(len(cycles)):
    print(f"{cycles[i]:<8} | {deg_rate[i]:<10.3f} | {voltage[i]:<8.2f} | {efficiency[i]:<8.3f} | {power_mw[i]:<8.2f} | {ions_released[i]:<8.4f}")

# SMILES for the active interface scaffold
smiles_fragment = "ClCC(Cl)CC(Cl)C(=O)O"
mol = Chem.MolFromSmiles(smiles_fragment)
print(f"\nMolecular Scaffold Validity: {mol is not None}")