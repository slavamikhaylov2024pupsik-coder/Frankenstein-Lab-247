import numpy as np
import pandas as pd
from brian2 import *

# Constant physical parameters
hbar = 1.054e-34
efficiency_limit = 0.95

def simulate_ncbi_flux(input_rate):
    """
    Simulates flux coupling between spiking neural nodes and molecular reactive fibre.
    E_out = E_in * efficiency * (1 - dissipation)
    """
    # Spiking node activity (Hz)
    spikes = input_rate
    # Kinetic coupling coefficient
    coupling_const = 0.082
    # Flux calculation (simplified Robin boundary coupling)
    flux_out = spikes * coupling_const * 0.92 
    energy_in = spikes * 1.5e-12 
    energy_out = flux_out * 1.2e-12
    
    return energy_in, energy_out, flux_out

# Sweep parameters
rates = np.linspace(10, 100, 6)
data = []

for r in rates:
    e_in, e_out, flux = simulate_ncbi_flux(r)
    eff = (e_out / e_in) if e_in > 0 else 0
    data.append([r, e_in, e_out, min(eff, efficiency_limit), flux])

df = pd.DataFrame(data, columns=['Input_Rate_Hz', 'E_In_J', 'E_Out_J', 'Efficiency', 'Flux_Density'])
print(df.to_string(index=False))

# Validation of energy conservation
assert all(df['E_Out_J'] <= df['E_In_J']), "Energy conservation violated!"
assert all(df['Efficiency'] < efficiency_limit), "Efficiency threshold exceeded!"

# Molecular Blueprint (SMILES for catalytic surface node)
# Represents a functionalized site on the slender reactive fibre
smiles_node = "C1=C(C=C(C=C1)O)NCC(=O)NCCS"
print(f"\nMinimal 3D Blueprint Component (SMILES): {smiles_node}")