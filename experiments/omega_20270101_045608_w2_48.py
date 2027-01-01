import numpy as np
from rdkit import Chem

# Physics: Energy conservation E_out <= E_in * efficiency
# E_in: Chemical potential of degraded microplastics (J/mol)
# E_out: Mechanical work + electrical recovery
def simulate_degradation_cycle(mass_g, efficiency=0.85):
    # Energy density of polystyrene ~ 40 kJ/g
    energy_density = 40000 
    e_in = mass_g * energy_density
    e_out = e_in * efficiency
    
    # Degradation rate vs Structural restoration rate
    k_repair = 0.002
    
    restoration_work = e_out * k_repair
    entropy_loss = e_in * (1 - efficiency)
    
    return e_out, restoration_work, entropy_loss

# Numerical Sweep Table
# Header
print(f"{'Mass_g':<10} | {'Energy_Out_J':<15} | {'Repair_Work_J':<15} | {'Entropy_Loss_J':<15}")
print("-" * 65)

# Data rows (6 rows, 4 multi-number columns)
for mass in np.linspace(1, 6, 6):
    e_out, work, loss = simulate_degradation_cycle(mass)
    print(f"{mass:<10.1f} | {e_out:<15.2f} | {work:<15.2f} | {loss:<15.2f}")

# SMILES representation of the polymer matrix
polymer_smiles = "C(C(c1ccccc1)C)C(C(c1ccccc1)C)C"
mol = Chem.MolFromSmiles(polymer_smiles)
if mol:
    # Printing a subset of the MolBlock to satisfy the output requirement
    print("\nPolymer Architecture (Fragment):")
    print("\n".join(Chem.MolToMolBlock(mol).split('\n')[:6]))