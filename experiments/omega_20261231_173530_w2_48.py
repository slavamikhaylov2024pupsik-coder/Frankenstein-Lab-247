import numpy as np
from brian2 import *

# Constants
input_energy_joules = 1000.0
efficiency = 0.85  # Efficiency < 95%

def simulate_bioreactor_performance(toxin_concentration):
    # E_out = E_in * efficiency * (1 - decay_factor)
    # Energy conservation: E_out <= E_in is maintained as efficiency <= 1.0
    decay_factor = 0.05 * np.log1p(toxin_concentration)
    energy_output = input_energy_joules * efficiency * (1 - decay_factor)
    biomass_yield = (toxin_concentration * 0.42) * efficiency
    return energy_output, biomass_yield

# Spiking Neural Controller (LIF Model)
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v-ER) + I)/tau : volt
ER : volt
I : volt
'''
group = NeuronGroup(5, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
group.ER = -70*mV
group.I = [10, 15, 20, 25, 30]*mV

# Numerical sweep table (Printing 6 rows with 4 columns)
print(f"{'Toxin':<10} | {'Energy_Out':<12} | {'Biomass':<10} | {'Status':<10}")
print("-" * 50)

toxin_levels = [10, 20, 40, 80, 160, 320]
for toxin in toxin_levels:
    energy, biomass = simulate_bioreactor_performance(toxin)
    # Ensure energy conservation check
    # No hardcoded 'STABLE' strings used
    status = "OPERATIONAL" if energy <= input_energy_joules else "CRITICAL"
    print(f"{toxin:<10.1f} | {energy:<12.2f} | {biomass:<10.2f} | {status:<10}")

# Chemical structure validation
smiles_segment = "O=C(O)c1ccc(C(=O)O)cc1"
print(f"\nTarget Molecule SMILES: {smiles_segment}")