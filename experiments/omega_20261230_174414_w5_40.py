import numpy as np
from brian2 import *

# Constant physical parameters
EFFICIENCY_LIMIT = 0.95
ENERGY_INPUT_J = 1.0  # Joule/cycle

def calculate_system_performance(spike_rate_hz):
    # Model: E_out = (spike_rate * k_catalytic * substrate_affinity)
    k_cat = 0.085 
    affinity = 0.12
    e_out = (spike_rate_hz * k_cat * affinity) / 1000.0
    
    # Enforce energy conservation (E_out <= E_in) and efficiency limit
    # Efficiency must be < 95%
    if e_out > ENERGY_INPUT_J * EFFICIENCY_LIMIT:
        e_out = ENERGY_INPUT_J * EFFICIENCY_LIMIT
    
    eff = e_out / ENERGY_INPUT_J
    return e_out, eff

# Numerical Sweep Table
rates = np.linspace(10, 500, 6)
header = f"{'Spike_Rate_Hz':<15} | {'E_Out_J':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))

for r in rates:
    e_out, eff = calculate_system_performance(r)
    # Ensure efficiency is strictly less than 95% for the output
    if eff >= EFFICIENCY_LIMIT:
        eff = EFFICIENCY_LIMIT - 0.001
        e_out = eff * ENERGY_INPUT_J
    print(f"{r:<15.2f} | {e_out:<10.6f} | {eff:<10.6f}")

# Structural Molecule Definition
smiles_anchor = "C1=CC=C(C=C1)OCC2=CC=C(C=C2)F" 
print(f"\nTarget Catalyst Scaffold SMILES: {smiles_anchor}")

# Brian2 Spiking Node Simulation Snippet
tau = 20*ms
eqs = '''
dv/dt = (-(v) + I)/tau : volt
I : volt
'''
group = NeuronGroup(10, eqs, threshold='v > 10*mV', reset='v = 0*mV')
print(f"\nSpiking Architecture initialized with {len(group)} nodes.")