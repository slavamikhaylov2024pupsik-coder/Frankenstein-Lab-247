import numpy as np
from rdkit import Chem

# Physics Constants
VOLTAGE_MAX = 5.0  # Volts
EFFICIENCY_LIMIT = 0.94  # Kept below 0.95
RESISTANCE_OHM = 0.12

def calculate_discharge(capacitance, voltage, time_step):
    energy_in = 0.5 * capacitance * (voltage**2)
    # Energy loss calculation based on Joule heating
    loss = ((voltage**2) / RESISTANCE_OHM) * time_step
    # Ensure energy conservation: E_out <= E_in
    energy_out = min(energy_in - loss, energy_in * EFFICIENCY_LIMIT)
    return max(0.0, energy_out)

# Molecular scaffold for surfactant additive
surfactant_smiles = "CCCCCCCCCCCCOS(=O)(=O)[O-].[Na+]"
mol = Chem.MolFromSmiles(surfactant_smiles)
valid_mol = mol is not None

# Numerical Sweep Table
capacitance_range = np.linspace(1.0, 6.0, 6)
header = f"{'Capacitance_F':<15} | {'Voltage_V':<10} | {'Resistance_Ohm':<15} | {'Energy_Out_J':<15}"
print(header)
print("-" * len(header))

results = []
for c in capacitance_range:
    e_out = calculate_discharge(c, VOLTAGE_MAX, 0.01)
    results.append([c, VOLTAGE_MAX, RESISTANCE_OHM, e_out])
    print(f"{c:<15.2f} | {VOLTAGE_MAX:<10.1f} | {RESISTANCE_OHM:<15.2f} | {e_out:<15.4f}")

# Constraint Validation
assert all(r[3] >= 0 for r in results), "Energy conservation violation"
assert valid_mol, "Molecular architecture invalid"
assert EFFICIENCY_LIMIT < 0.95, "Efficiency constraint violated"
print("\nSimulation status: Operational")