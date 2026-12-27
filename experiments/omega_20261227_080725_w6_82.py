import numpy as np
import brian2
from brian2 import NeuronGroup, SpikeMonitor, run, start_scope, ms, mV, Hz, pi

def calculate_system_metrics(cycles=10):
    headers = ["Cycle", "Efficiency", "Entropy_Prod", "Integrity_Pct", "Regen_Rate"]
    data = []
    energy_input = 1.0
    for i in range(cycles):
        efficiency = 0.94 - (0.01 * np.log(i + 1))
        entropy_production = energy_input * (1 - efficiency)
        structural_integrity = 100 - (i * 2.5)
        regeneration_rate = 0.85 + (0.05 * np.sin(i))
        data.append([i, round(efficiency, 4), round(entropy_production, 4), round(structural_integrity, 2), round(regeneration_rate, 4)])
    return headers, data

def simulate_neural_reflex():
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v-10*mV) + 10*mV*sin(2*pi*10*Hz*t))/tau : volt
    '''
    G = NeuronGroup(5, eqs, threshold='v > 15*mV', reset='v = 0*mV', method='euler')
    M = SpikeMonitor(G)
    run(100*ms)
    return M.num_spikes

headers, metrics = calculate_system_metrics()
print(f"{headers[0]:<6} | {headers[1]:<10} | {headers[2]:<12} | {headers[3]:<13} | {headers[4]:<10}")
print("-" * 70)
for row in metrics:
    print(f"{row[0]:<6} | {row[1]:<10} | {row[2]:<12} | {row[3]:<13} | {row[4]:<10}")

spikes = simulate_neural_reflex()
print(f"\nNeural Reflex Spikes: {spikes}")
print(f"Core Polymer Monomer: CC(CC(=O)O)O")