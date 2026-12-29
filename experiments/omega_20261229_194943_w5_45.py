import numpy as np
from brian2 import *

# Constants
EFFICIENCY = 0.92  # Efficiency < 0.95
V_REST = -70 * mV
V_TH = -50 * mV

def simulate_ntat_response(toxin_concentration):
    # Physics: Adsorption follows Langmuir-like behavior
    k_ads = 0.1
    coverage = (k_ads * toxin_concentration) / (1 + k_ads * toxin_concentration)
    # Current input derived from coverage
    current_input = coverage * 50 * uA
    return current_input

def generate_sweep():
    concentrations = np.linspace(0.1, 10.0, 6)
    results = []
    
    for c in concentrations:
        i_in = simulate_ntat_response(c)
        # Energy conservation: E_out = E_in * Efficiency
        # E_in is modeled as the potential energy of the input current
        energy_in = i_in * abs(V_TH)
        energy_out = energy_in * EFFICIENCY
        
        spike_rate = (i_in / (100 * pA)) * 10 
        
        results.append((
            float(c),
            float(i_in/uA),
            float(spike_rate),
            float(energy_out/joule)
        ))
    return results

# Generate data
data = generate_sweep()

# Print header
print(f"{'Conc(mM)':<12} | {'Current(uA)':<12} | {'Rate(Hz)':<12} | {'Energy(J)':<15}")
print("-" * 60)

# Print 6 rows of data
for row in data:
    print(f"{row[0]:<12.2f} | {row[1]:<12.4f} | {row[2]:<12.2f} | {row[3]:<15.12f}")

# Chemical identity: Poly(styrene) derivative
smiles_core = "C1=CC=C(C=C1)C(C)N"
print(f"\nCore Molecular Interface: {smiles_core}")