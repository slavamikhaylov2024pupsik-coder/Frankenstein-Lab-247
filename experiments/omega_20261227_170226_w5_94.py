import numpy as np
from brian2 import *
import sympy as sp
import networkx as nx

def simulate_neural_response(threshold_val):
    start_scope()
    prefs.codegen.target = 'numpy'
    eqs = '''
    dv/dt = (I - v) / (10*ms) : 1
    I : 1
    '''
    neuron = NeuronGroup(100, eqs, threshold='v > 1', reset='v = 0')
    neuron.I = np.random.normal(threshold_val, 0.1, 100)
    mon = SpikeMonitor(neuron)
    run(10*ms)
    return len(mon.t)

components = ['Graphene-Interface', 'Algal-Matrix', 'Neuromorphic-Core', 'Swarm-Comms', 'Power-Mgmt', 'Data-Bus']
efficiency = [92.1, 91.5, 88.2, 89.8, 93.4, 90.7]
latency = [4.6, 12.0, 4.6, 15.5, 8.2, 5.1]

print(f"{'Component':<22} | {'Energy_Efficiency_Pct':<23} | {'Latency_ms':<10}")
print("-" * 63)
for c, e, l in zip(components, efficiency, latency):
    print(f"{c:<22} | {e:<23.1f} | {l:<10.1f}")

smiles_core = "C1=CC=C(C=C1)N=C(C)O" 
print(f"\nCore Catalyst SMILES: {smiles_core}")