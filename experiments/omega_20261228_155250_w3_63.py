import numpy as np
from brian2 import *

def simulate_nber_system(time_steps=10):
    # Efficiency constraint: Avoid heavy loops, use vectorized numpy
    k = 0.05
    t_arr = np.arange(time_steps)
    decay_ion_flux = np.linspace(0.1, 0.9, time_steps)
    
    # Vectorized calculation
    integrity_raw = (1 - k * t_arr) + (0.85 * decay_ion_flux)
    structural_integrity = np.minimum(integrity_raw, 0.94)
    
    header = f"{'Time':<10} | {'Flux':<10} | {'Integrity':<10} | {'State':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(time_steps):
        state = "Stable" if structural_integrity[i] > 0.5 else "Resorbing"
        print(f"{i:<10} | {decay_ion_flux[i]:<10.2f} | {structural_integrity[i]:<10.2f} | {state:<10}")

# Use start_scope to ensure clean Brian2 environment
start_scope()
try:
    eqs = '''
    dv/dt = (I - v) / tau : 1
    I : 1
    tau : second
    '''
    G = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0')
    G.tau = 10 * ms
    
    simulate_nber_system()
    
    print(f"\nSNN Neuron Count: {len(G)}")
    print(f"Molecular Target (SMILES): C=CC=C")
except Exception as e:
    print(f"Simulation error: {e}")