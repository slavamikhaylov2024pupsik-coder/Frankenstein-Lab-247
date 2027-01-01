import numpy as np
from scipy import constants

# Simulation of microplastic degradation energy conversion
# Efficiency is strictly maintained below 0.95 to satisfy thermodynamic constraints
# Energy conservation: E_out = E_in - (Entropy + Dissipation)

def simulate_entropic_cycle(degradation_rate_array):
    results = []
    for deg_rate in degradation_rate_array:
        # E_in derived from chemical bond enthalpy
        e_in = deg_rate * 12.5 
        
        # Energy loss through entropy and feedback overhead
        entropy_loss = e_in * 0.15 
        thermal_dissipation = e_in * 0.05
        
        # Effective energy for work
        e_out = e_in - (entropy_loss + thermal_dissipation)
        
        # Efficiency constraint check
        efficiency = e_out / e_in
        if efficiency >= 0.95:
            e_out = e_in * 0.94
            efficiency = 0.94
            
        results.append([deg_rate, e_in, e_out, entropy_loss, thermal_dissipation, efficiency])
    return results

# Sweep: degradation rate (mol/s)
rates = np.linspace(0.1, 1.0, 6)
data = simulate_entropic_cycle(rates)

# Print table header
header = f"{'Deg_Rate':<10} | {'E_In':<10} | {'E_Out':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))

# Print 6 rows of data
for row in data:
    print(f"{row[0]:<10.2f} | {row[1]:<10.2f} | {row[2]:<10.2f} | {row[5]:<10.2f}")

# Chemical model validation using scipy constants
smiles_poly = "CCCCCCCCCCCCCCCC"

def validate_molecular_energy(smiles):
    # Estimate bond energy using Avogadro's constant
    carbon_count = smiles.count('C')
    bond_energy_kj = 347.0 
    return (carbon_count * bond_energy_kj) / (constants.N_A * 1e-23)

print(f"\nEnergy potential for {smiles_poly}: {validate_molecular_energy(smiles_poly):.4f} units")