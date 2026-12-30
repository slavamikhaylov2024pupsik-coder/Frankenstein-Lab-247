import numpy as np
from scipy import integrate
from rdkit import Chem

# Physics: Tendon-Driven Hysteresis Model
# E_out = E_in * efficiency * (1 - Hysteresis_Loss)
def calculate_system_efficiency(input_power, friction_coeff):
    # Base efficiency chosen to be strictly < 0.95 (e.g., 0.90)
    base_eff = 0.90
    hysteresis_loss = 0.05 * friction_coeff
    eff = base_eff - hysteresis_loss
    return input_power * eff

# Verification sweep
print(f"{'Input_Power':<15} | {'Friction':<10} | {'Efficiency':<10} | {'Output_Power':<15}")
print("-" * 60)

power_levels = [10.0, 12.5, 15.0, 17.5, 20.0, 22.5]
for p in power_levels:
    fric = 0.5
    # Calculate effective efficiency ratio (< 0.95 and E_out <= E_in guaranteed)
    base_eff = 0.90
    hysteresis_loss = 0.05 * fric
    eff = base_eff - hysteresis_loss
    out = calculate_system_efficiency(p, fric)
    print(f"{p:<15.2f} | {fric:<10.2f} | {eff:<10.3f} | {out:<15.2f}")

# Molecule: Quinoline-derivative for chemical sensing (SMILES)
mol = Chem.MolFromSmiles('C1=CC=C2N=CC=CC2=C1')
if mol:
    print(f"\nSensing_Agent_SMILES: {Chem.MolToSmiles(mol)}")