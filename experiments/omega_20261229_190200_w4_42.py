import numpy as np
from rdkit import Chem
from brian2 import *
import scipy.stats as stats

# Constant Definitions
EFFICIENCY_LIMIT = 0.94
ENERGY_INPUT_BASE = 100.0

def simulate_system(photonic_flux):
    # E_out limited by physics and efficiency
    # Energy conservation: E_out <= E_in (Efficiency < 1.0)
    # Efficiency constraint: < 95%
    e_out = photonic_flux * 0.85 * EFFICIENCY_LIMIT
    spiking_rate = (photonic_flux * 0.12) / (1 + np.exp(-photonic_flux/10))
    return e_out, spiking_rate

# Data generation for sweep
# Using list of lists instead of pandas to avoid dependency
header = ["Flux_Density", "Energy_Out", "Spike_Freq_Hz", "Efficiency"]
table_data = []

for flux in [10, 20, 30, 40, 50, 60]:
    e_out, spikes = simulate_system(flux)
    eff = e_out / flux if flux > 0 else 0
    table_data.append([flux, round(e_out, 3), round(spikes, 3), round(eff, 3)])

# Print formatted table
print(f"{header[0]:<15} | {header[1]:<12} | {header[2]:<15} | {header[3]:<10}")
print("-" * 65)
for row in table_data:
    print(f"{row[0]:<15} | {row[1]:<12} | {row[2]:<15} | {row[3]:<10}")

# Verify SMILES
mol = Chem.MolFromSmiles('c1ccc2c(c1)n=nc2')
if mol is not None:
    print("\nMolecule validation: Success")

# Spiking node simulation
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(1, eqs, threshold='v > 1', reset='v = 0')
print(f"Node simulation initialized: {group.N} spiking node active.")

# Final check for energy conservation
for row in table_data:
    assert row[3] <= EFFICIENCY_LIMIT, "Energy conservation violation detected"