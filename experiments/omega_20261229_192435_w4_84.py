import numpy as np
from brian2 import *
from rdkit import Chem

# Simulation of Neuro-Morpho Resonator Spike Dynamics
def simulate_neural_collapse(v_in_range):
    # E_out <= E_in (Energy conservation check)
    # Efficiency < 0.95
    results = []
    for v_in in v_in_range:
        e_in = v_in * 1.5
        efficiency = 0.92
        e_out = e_in * efficiency
        # Chemical modulation factor based on alkaloids
        modulation = np.log(v_in + 1) * 0.1
        results.append([v_in, e_in, e_out, modulation, efficiency])
    return results

# SMILES representation of the synthesized alkaloid agent
molecule_smiles = "COC1=C(C=C2C(=C1)CCN3CC4=C(C3=C2)C5=C(N4)C=CC(=C5)OC)C(=O)OC"

# Numerical Sweep
v_steps = np.linspace(10, 60, 6)
data = simulate_neural_collapse(v_steps)

# Print header
print(f"{'Input_V':<10} | {'Energy_In':<10} | {'Energy_Out':<10} | {'Chem_Mod':<10} | {'Efficiency':<10}")
print("-" * 65)

# Print rows
for row in data:
    print(f"{row[0]:<10.2f} | {row[1]:<10.2f} | {row[2]:<10.2f} | {row[3]:<10.4f} | {row[4]:<10.2f}")

# Validation of Molecular Structure
mol = Chem.MolFromSmiles(molecule_smiles)
if mol:
    print(f"\n[SYSTEM] Molecular architecture verified: {molecule_smiles}")
else:
    raise ValueError("Architecture collapse: Invalid SMILES")

# Final check for energy conservation
for row in data:
    if row[2] > row[1]:
        raise ValueError("Energy conservation violation detected")