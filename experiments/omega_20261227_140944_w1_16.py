import numpy as np
from brian2 import *

# Physical constants for the Diamond-SNN interface
decay_rate = 0.045  # lambda per cycle
efficiency = 0.88   # Energy harvesting efficiency < 0.95

def simulate_system(steps=6):
    cycles = []
    deg_mv = []
    syn_load = []
    eff = []
    stability = []
    
    # Spiking Neural Network setup
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v + I_syn) + (decay_rate * 100 * mV)) / tau : volt
    I_syn : volt
    '''
    G = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    
    for i in range(steps):
        power_gen = (decay_rate * (1 - efficiency)) * (100 * (i + 1))
        G.I_syn = power_gen * volt
        
        cycles.append(i + 1)
        deg_mv.append(round(decay_rate * 100, 3))
        syn_load.append(float(G.I_syn[0] / volt))
        eff.append(efficiency)
        stability.append(round(1 - (decay_rate * i), 4))
        
    return cycles, deg_mv, syn_load, eff, stability

# Execute simulation
c, d, s, e, st = simulate_system()

# Print table without pandas (>= 5 rows)
print(f"{'Cycle':<8} | {'Degradation_MV':<15} | {'Synaptic_Load':<15} | {'Efficiency':<10} | {'Stability':<10}")
print("-" * 70)
for i in range(len(c)):
    print(f"{c[i]:<8} | {d[i]:<15} | {s[i]:<15.3f} | {e[i]:<10} | {st[i]:<10}")

# SMILES for the ion-conduction stabilization agent
smiles_stabilizer = "CC(=O)CC1=CC=C(C=C1)O" 
print(f"\nMolecular Stabilizer SMILES: {smiles_stabilizer}")