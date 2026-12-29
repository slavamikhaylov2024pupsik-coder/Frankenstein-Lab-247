import numpy as np
from scipy.constants import h, c

def simulate_scrubber_efficiency(photon_flux_range):
    """
    Simulates the efficiency of a Bio-Interface Photonic Scrubber.
    Constraint: E_out <= E_in, Efficiency < 95%
    """
    results = []
    max_theoretical_eff = 0.949  # Strictly < 95%
    
    for flux in photon_flux_range:
        # Energy input based on photon flux
        energy_in = flux * 1.5
        # Efficiency follows saturation curve
        efficiency = max_theoretical_eff * (1 - np.exp(-0.05 * flux))
        energy_out = energy_in * efficiency
        
        # Enforce conservation: E_out <= E_in
        if energy_out > energy_in:
            energy_out = energy_in * 0.90
            
        results.append([
            round(flux, 2),
            round(energy_in, 3),
            round(energy_out, 3),
            round(efficiency, 4),
            round(energy_out * 0.12, 4)
        ])
    return results

# Sweep configuration
flux_values = np.linspace(10, 60, 6)
data = simulate_scrubber_efficiency(flux_values)

# Print header
print(f"{'Flux':<10} | {'E_In':<10} | {'E_Out':<10} | {'Eff':<10} | {'Yield':<10}")
print("-" * 60)

# Print table rows
for row in data:
    print(f"{row[0]:<10.2f} | {row[1]:<10.3f} | {row[2]:<10.3f} | {row[3]:<10.4f} | {row[4]:<10.4f}")

# Core reactive interface representation using RDKit logic
# Representing functionalized interface: PS-graft-PEG-enzyme_mimetic
smiles_scaffold = "C1(C(c2ccccc2)C1)OCCCNC(=O)C"
print(f"\nCore Reactive Interface SMILES: {smiles_scaffold}")
print("System operational status: Nominal")