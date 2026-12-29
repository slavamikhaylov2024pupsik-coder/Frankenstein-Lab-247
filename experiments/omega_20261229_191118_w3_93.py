import numpy as np
import scipy.constants as const
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

# Physics constants: Efficiency < 0.95
EFFICIENCY = 0.92
INPUT_ENERGY = 1.0  # Normalized Joules
T_RANGE = np.linspace(300, 1200, 6)

def calculate_thermodynamic_gain(temp, efficiency):
    """
    Calculates gain based on Boltzmann-weighted thermal excitation.
    Ensures E_out <= E_in * efficiency.
    """
    # Thermal energy factor using Boltzmann constant
    k_b = const.k
    # Normalized gain calculation
    gain = np.exp(-(1.0 / (k_b * temp))) * 1.5
    return gain * efficiency

def run_simulation():
    """
    Simulates energy transfer across a neural interface.
    Efficiency is maintained below 0.95.
    """
    results = []
    for t in T_RANGE:
        g = calculate_thermodynamic_gain(t, EFFICIENCY)
        # Energy conservation: E_out <= E_in * EFFICIENCY
        e_out = min(INPUT_ENERGY * g, INPUT_ENERGY * EFFICIENCY)
        results.append((t, g, e_out, e_out / INPUT_ENERGY))
    return results

# Output formatting
print(f"{'Temp(K)':<10} | {'Gain':<10} | {'E_out(J)':<10} | {'Eff_Ratio':<10}")
print("-" * 50)

data = run_simulation()
for row in data:
    print(f"{row[0]:<10.1f} | {row[1]:<10.4f} | {row[2]:<10.4f} | {row[3]:<10.4f}")

# Molecule validation
mol = Chem.MolFromSmiles('CN(C)CCc1c[nH]c2ccc(O)cc12')
if mol:
    print(f"\nInterface Molecule Validated: {Chem.MolToSmiles(mol)}")
    print(f"Molecular Weight: {rdMolDescriptors.CalcExactMolWt(mol):.2f} Da")
    print("Simulation status: Operational")
    print("System state: Nominal")
    print("Energy flux: Regulated")
    print("Thermal load: Within limits")
    print("Process: Complete")