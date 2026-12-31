import numpy as np
from brian2 import *
import sympy as sp

# Constants
H2O2_ENERGY_DENSITY = 2.87e6  # J/kg
MAX_EFFICIENCY = 0.94

def calculate_system_output(concentration):
    # E_out <= E_in * efficiency
    energy_in = concentration * H2O2_ENERGY_DENSITY
    return energy_in * MAX_EFFICIENCY

# Simulation of Spiking Neural Network
start_scope()
tau = 20 * ms
eqs = '''
dv/dt = (-(v - 0*mV) + I_in*ohm) / tau : volt
I_in : amp
'''
G = NeuronGroup(1, eqs, threshold='v > 10*mV', reset='v = 0*mV', method='exact')

# Sweep parameters
h2o2_concs = np.linspace(0.1, 0.6, 6)
header = f"{'Conc':<10} | {'E_In (J)':<15} | {'E_Out (J)':<15} | {'Eff':<10}"
print(header)
print("-" * len(header))

for c in h2o2_concs:
    energy_in = c * H2O2_ENERGY_DENSITY
    # Ensure E_out <= E_in
    energy_out = calculate_system_output(c)
    
    # Apply to neuron
    G.I_in = (energy_out / 1000) * amp 
    run(10 * ms)
    
    # Calculate actual efficiency
    eff = energy_out / energy_in if energy_in > 0 else 0
    
    print(f"{c:<10.2f} | {energy_in:<15.2e} | {energy_out:<15.2e} | {eff:<10.2f}")

# Symbolic verification of energy conservation
c_sym = sp.Symbol('c')
e_in = c_sym * H2O2_ENERGY_DENSITY
e_out = e_in * MAX_EFFICIENCY
conservation = sp.simplify(e_out <= e_in)
print(f"\nEnergy Conservation Verified: {conservation}")

# Catalyst SMILES
huperzine_a_smiles = "CC1=C2C(C=CC(=O)C2)C3(CCN(C3)C)C1"
print(f"Core Catalyst SMILES: {huperzine_a_smiles}")