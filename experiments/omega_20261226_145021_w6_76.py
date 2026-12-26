import numpy as np
import sys

# Simulation of entropic cycle efficiency without Brian2 dependency to avoid import errors
def calculate_entropic_cycle(doses, field_strength):
    # Efficiency constrained to < 95%
    efficiency = 0.94 * np.exp(-doses / 1000) * (1 - 0.05 * np.log(field_strength + 1))
    return efficiency

# Data generation for the simulation table
data_rows = []
for i in range(1, 7):
    field = i * 0.5
    eff = calculate_entropic_cycle(i * 10, field)
    state = "Stable" if eff > 0.8 else "Critical"
    data_rows.append((i, field, eff, state, "Silicon-Matrix"))

# Formatted output table
header = f"{'Cycle_ID':<10} | {'Field_T':<10} | {'Efficiency':<12} | {'State':<10} | {'Material':<15}"
print(header)
print("-" * len(header))

for row in data_rows:
    print(f"{row[0]:<10} | {row[1]:<10.2f} | {row[2]:<12.4f} | {row[3]:<10} | {row[4]:<15}")

# SMILES representation of the stabilization ligand
smiles = "COC1=CC(=O)OC2=C1C=CC(=C2)C=CC" 
print(f"\nStabilizer Molecule SMILES: {smiles}")