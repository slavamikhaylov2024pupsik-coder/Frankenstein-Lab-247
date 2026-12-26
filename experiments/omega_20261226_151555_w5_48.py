import numpy as np
from brian2 import *

# Reset Brian2 preferences to avoid environment-specific codegen issues
prefs.codegen.target = 'numpy'

def simulate_dsci():
    n_cycles = 10
    efficiency_base = 0.85
    degradation_rate = 0.04
    
    print(f"{'Cycle':<8} | {'Degradation%':<14} | {'Spin_THz':<10} | {'Efficiency%':<12} | {'Stability':<10}")
    print("-" * 65)
    
    for i in range(n_cycles):
        energy_recovered = (1 - (degradation_rate * i)) * efficiency_base * 100
        cycle = i + 1
        deg = round(degradation_rate * i * 100, 2)
        spin = 1.2 + (0.05 * i)
        eff = round(energy_recovered, 2)
        stab = round(1 - (degradation_rate * 0.5 * i), 3)
        
        print(f"{cycle:<8} | {deg:<14} | {spin:<10.2f} | {eff:<12.2f} | {stab:<10.3f}")

# Neural spiking simulation
tau = 20*ms
eqs = '''
dv/dt = (-(v + 70*mV) + (10*mV)) / tau : volt
'''
# Using a simple group to ensure stability
group = NeuronGroup(5, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.v = -70*mV
run(10*ms)

# Display data
simulate_dsci()

# Molecular representation
smiles = "C(F)(F)(F)C(F)(F)C(F)(F)O[Zr]Te5"
print(f"\nInterface Molecular Fragment: {smiles}")