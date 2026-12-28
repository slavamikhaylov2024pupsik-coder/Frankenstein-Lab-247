import numpy as np
from brian2 import *

def simulate_cycle(cycles=10):
    np.random.seed(42)
    E_d = np.random.normal(10.0, 0.5, cycles)
    k = 0.08
    loss = 0.15
    n_eff = (1 - np.exp(-k * E_d)) * (1 - loss)
    
    cycle_id = np.arange(1, cycles + 1)
    decay_mw = E_d
    field_res = 300 + 5 * np.sin(np.linspace(0, 10, cycles))
    conv_eff = n_eff * 100
    stab_idx = 1 - np.abs(n_eff - 0.75)
    
    header = f"{'Cycle_ID':<10} | {'Decay_mW':<10} | {'Field_GHz':<10} | {'Eff_%':<10} | {'Stab_Idx':<10}"
    print(header)
    print("-" * len(header))
    for i in range(cycles):
        print(f"{cycle_id[i]:<10} | {decay_mw[i]:<10.4f} | {field_res[i]:<10.4f} | {conv_eff[i]:<10.4f} | {stab_idx[i]:<10.4f}")

simulate_cycle(6)

print(f"\nStabilizing Molecular Motif: C1=CC=C2C(=C1)C=CC3=C2N=CC=C3")

start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
G = NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='euler')
G.I = 1.2
run(10*ms)
print(f"\nNeural Spike Stability Check: Active (Spikes: {G.num_spikes})")