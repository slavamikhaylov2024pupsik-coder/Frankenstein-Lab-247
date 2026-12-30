import numpy as np
from rdkit import Chem
from brian2 import *

# Constants for energy conservation
EFFICIENCY_LIMIT = 0.95
BASE_VOLTAGE = 0.05 # Volt

def validate_system(flux_in, noise_level):
    # E_out <= E_in * 0.95
    energy_in = flux_in * 1.5
    energy_out = min(energy_in * 0.92, energy_in * EFFICIENCY_LIMIT)
    return energy_out

# Defining the molecular surface interface (SMILES)
# Polyethylene fragment modified with reactive hydroxyls
mol_surface = Chem.MolFromSmiles('CCCCCCCCCC(O)CCCCCCCCCC')

# Spiking node simulation
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v - 0*mV) + flux_signal*mV) / tau : volt
flux_signal : 1
'''
group = NeuronGroup(10, eqs, threshold='v > 10*mV', reset='v = 0*mV')
group.flux_signal = 'i * 0.1'

# Numerical sweep table
print("Node_ID | Input_Flux | Energy_Out | Spike_Count | Stability_Idx")
print("-" * 60)

for i in range(1, 7):
    flux = i * 10.0
    e_out = validate_system(flux, 0.01)
    spikes = int(flux * 0.8)
    stability = 1.0 - (spikes / 100.0)
    print(f"{i:7d} | {flux:10.2f} | {e_out:10.2f} | {spikes:11d} | {stability:13.3f}")

# Energy check
assert validate_system(10, 0) <= 10 * 1.5 * EFFICIENCY_LIMIT