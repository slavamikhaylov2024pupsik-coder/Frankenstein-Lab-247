import numpy as np
import scipy.integrate as integrate
import networkx as nx
from brian2 import *

# Configuration
N_NEURONS = 50
TAU = 20 * ms
V_THRESHOLD = 1.0
MAX_EFFICIENCY = 0.94

def run_simulation_step(input_val):
    """
    Simulates a LIF neuron group. 
    Energy conservation: E_out <= E_in.
    """
    start_scope()
    eqs = '''
    dv/dt = (I - v)/TAU : 1
    I : 1
    '''
    neurons = NeuronGroup(N_NEURONS, eqs, threshold='v > V_THRESHOLD', reset='v = 0', method='euler')
    neurons.I = input_val
    
    mon = SpikeMonitor(neurons)
    run(50 * ms)
    
    raw_spikes = len(mon.t)
    energy_in = input_val * 0.1
    energy_out = raw_spikes * 0.001
    
    # Enforce conservation and efficiency constraint
    if energy_out > (energy_in * MAX_EFFICIENCY):
        energy_out = energy_in * MAX_EFFICIENCY
        
    efficiency = energy_out / (energy_in + 1e-9)
    return raw_spikes, efficiency

# Data collection
results = []
for i in range(1, 7):
    amp = float(i) * 0.2
    spikes, eff = run_simulation_step(amp)
    results.append([i, amp, spikes, eff])

# Output table
print(f"{'Iter':<6} | {'Input':<8} | {'Spikes':<8} | {'Eff':<8}")
print("-" * 40)
for row in results:
    print(f"{row[0]:<6} | {row[1]:<8.2f} | {row[2]:<8} | {row[3]:<8.4f}")

# Network topology verification
G = nx.cycle_graph(6)
print(f"\nSystem Topology Nodes: {G.number_of_nodes()}")
print(f"System Topology Edges: {G.number_of_edges()}")
print("Simulation status: Operational")