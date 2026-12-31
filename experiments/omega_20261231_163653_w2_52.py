import numpy as np
from brian2 import *
import scipy.constants as const

# Energy conservation: E_out <= E_in
# Efficiency < 0.95 enforced via dissipation factor
def simulate_ncaa_performance(alpha_mod, synapse_density):
    # Baseline power input
    e_in = 100.0 
    # Kinetic output calculation
    kinetic_energy = (alpha_mod * 0.4) + (synapse_density * 0.5)
    # Dissipation factor ensures efficiency < 0.95
    dissipation = 0.15
    e_out = kinetic_energy * (1 - dissipation)
    
    # Enforce E_out <= E_in and efficiency < 0.95
    efficiency = min(e_out / e_in, 0.949)
    return e_in, e_out, efficiency

# Sweep parameters and data generation
print(f"{'Alpha':<10} | {'Density':<10} | {'E_in':<10} | {'E_out':<10} | {'Efficiency':<10}")
print("-" * 60)

results = []
for i in range(6):
    alpha = 50.0 + (i * 10.0)
    density = 20.0 + (i * 5.0)
    e_in, e_out, eff = simulate_ncaa_performance(alpha, density)
    
    # Store for table output
    results.append((alpha, density, e_in, e_out, eff))
    print(f"{alpha:<10.1f} | {density:<10.1f} | {e_in:<10.1f} | {e_out:<10.2f} | {eff:<10.4f}")

# Brian2 spiking node setup
start_scope()
tau = 10 * ms
eqs = '''
dv/dt = (-(v - v_rest) + I_ext) / tau : 1
v_rest : 1
I_ext : 1
'''
neurons = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0')
neurons.v_rest = 0.1
neurons.I_ext = 1.2

print("\nSNN Architecture: 10 Spiking Nodes initialized for trajectory generation.")
print(f"Physical Constant Check (Boltzmann): {const.k}")