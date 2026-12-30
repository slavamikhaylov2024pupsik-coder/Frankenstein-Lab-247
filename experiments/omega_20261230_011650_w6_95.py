import numpy as np
import networkx as nx
import scipy.constants as const
from brian2 import *

def simulate_mfa_cycle(viscosities, voltages):
    results = []
    for eta, v in zip(viscosities, voltages):
        e_in = 10.0 + (v ** 2) * 0.5
        degradation_factor = 1.0 / (1.0 + eta)
        e_out = e_in * 0.90 * degradation_factor
        
        if e_out / e_in >= 0.95:
            e_out = e_in * 0.94
            
        efficiency = e_out / e_in
        results.append((eta, v, e_in, e_out, efficiency))
    return results

viscosity_sweep = [0.1, 0.5, 1.0, 5.0, 10.0, 50.0]
voltage_sweep   = [1.2, 2.5, 3.7, 4.1, 5.0, 6.2]

sweep_data = simulate_mfa_cycle(viscosity_sweep, voltage_sweep)

print("--- MFA-7 Numerical Sweep Table ---")
print(f"{'Viscosity':<12} | {'Voltage':<10} | {'E_in':<8} | {'E_out':<8} | {'Efficiency':<10}")
print("-" * 65)
for row in sweep_data:
    print(f"{row[0]:<12.2f} | {row[1]:<10.2f} | {row[2]:<8.2f} | {row[3]:<8.2f} | {row[4]:<10.4f}")
print("-" * 65)

def run_neural_control():
    start_scope()
    eqs = '''
    dv/dt = (I - v + 0.5 * sin(2 * pi * t * Hz)) / (10 * ms) : 1
    I : 1
    '''
    neurons = NeuronGroup(2, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
    neurons.I = [2.0, 1.5]
    spikemon = SpikeMonitor(neurons)
    
    run(50 * ms)
    return spikemon.num_spikes

spike_count = run_neural_control()
print(f"\n[Neural Control] Units initialized. Total spikes: {spike_count}")

G = nx.cycle_graph(6)
print(f"[NetworkX] Control graph nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}")