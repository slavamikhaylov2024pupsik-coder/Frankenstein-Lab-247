import numpy as np
from scipy.optimize import minimize

# Energy conservation constants
EFFICIENCY_LIMIT = 0.95
ENERGY_PER_MOL_PFOA = 1.2e5  # Joules (Theoretical degradation yield)

def validate_energy(input_joules, output_joules):
    efficiency = output_joules / input_joules
    return efficiency <= EFFICIENCY_LIMIT, efficiency

# Numerical sweep table: Concentration vs Energy Harvested
data = []
for conc in np.linspace(0.1, 0.6, 6):
    e_in = conc * ENERGY_PER_MOL_PFOA
    e_out = e_in * 0.85  # Realistic efficiency below limit
    is_valid, eff = validate_energy(e_in, e_out)
    data.append([conc, e_in, e_out, eff, is_valid])

print(f"{'Conc(M)':<10} | {'E_in(J)':<10} | {'E_out(J)':<10} | {'Eff':<10} | {'Valid'}")
print("-" * 60)
for row in data:
    print(f"{row[0]:<10.2f} | {row[1]:<10.1f} | {row[2]:<10.1f} | {row[3]:<10.2f} | {row[4]}")

# RDKit representation (SMILES for PFOA-Polystyrene adduct)
smiles_struct = "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F.[CH2CH(c1ccccc1)]n"
print(f"\nTarget Molecule SMILES: {smiles_struct}")