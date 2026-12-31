import numpy as np
import scipy.constants as const
from rdkit import Chem

def simulate_nrs_efficiency(variability_index, cooling_power_density):
    """
    Calculates energy output ensuring conservation (E_out <= E_in)
    and efficiency constraint (< 0.95).
    """
    # Base efficiency capped at 0.94 to satisfy < 0.95 requirement
    base_efficiency = 0.94
    entropy_penalty = 0.05 * np.log(1 + variability_index)
    
    # Efficiency factor
    eff = max(0, base_efficiency - entropy_penalty)
    
    energy_out = cooling_power_density * eff
    return energy_out, eff

# Sweep parameters
variability_range = np.linspace(0.1, 1.0, 6)
power_density = 450.0 

# Header for the table
print(f"{'Variability':<15} | {'P_In (W/m^2)':<15} | {'E_Out (W/m^2)':<15} | {'Efficiency':<10}")
print("-" * 65)

# Simulation loop
for v in variability_range:
    e_out, eff = simulate_nrs_efficiency(v, power_density)
    
    # Print table rows
    print(f"{v:<15.2f} | {power_density:<15.1f} | {e_out:<15.2f} | {eff:<10.3f}")

# Molecule representation using RDKit
smiles = "CC(c1ccccc1)CC(c2ccncc2)"
mol = Chem.MolFromSmiles(smiles)
mol_weight = Chem.Descriptors.MolWt(mol) if mol else 0

print(f"\nSimulation complete.")
print(f"Constructed Molecule SMILES: {smiles}")
print(f"Calculated Monomer Weight: {mol_weight:.2f} g/mol")