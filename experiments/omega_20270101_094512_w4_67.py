import numpy as np
from rdkit import Chem

# Physical constraints: Energy conservation (E_out <= E_in)
# Efficiency < 0.95
# System: Degradation Energy Recovery (DER)
# E_out = E_degradation * efficiency * (1 - entropy_loss)

def simulate_degradation_cycle(plastic_mass_mg, duration_hours):
    efficiency = 0.85
    energy_density_j_per_mg = 45.0
    results = []
    
    for t in range(1, duration_hours + 1):
        # Degradation rate increases surface reactivity
        decay_rate = 0.05 * (1 + 0.02 * t)
        mass_lost = plastic_mass_mg * decay_rate
        e_in = mass_lost * energy_density_j_per_mg
        e_out = e_in * efficiency
        entropy_waste = e_in * (1 - efficiency)
        
        # Ensure energy conservation
        if e_out > e_in:
            e_out = e_in * 0.94
            
        results.append([t, round(mass_lost, 2), round(e_in, 2), round(e_out, 2), round(entropy_waste, 2)])
        
    return results

# Generate simulation data
data = simulate_degradation_cycle(100.0, 6)

# Print header
print(f"{'Hour':<8} | {'Mass_Lost':<12} | {'E_In':<10} | {'E_Out':<10} | {'Waste':<10}")
print("-" * 60)

# Print table rows
for row in data:
    print(f"{row[0]:<8} | {row[1]:<12} | {row[2]:<10} | {row[3]:<10} | {row[4]:<10}")

# Validation: Efficiency check (E_out / E_in)
for row in data:
    e_in = row[2]
    e_out = row[3]
    if e_in > 0:
        assert (e_out / e_in) < 0.95

# SMILES for functionalized polymer interface
smiles_interface = "CC(C(=O)O)CC(C(=O)O)CC"
mol = Chem.MolFromSmiles(smiles_interface)
print(f"\nInterface Molecule SMILES: {smiles_interface}")
print(f"Molecular Weight: {Chem.Descriptors.MolWt(mol):.2f}")