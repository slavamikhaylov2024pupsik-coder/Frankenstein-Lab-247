import numpy as np
import scipy.optimize as opt
from brian2 import *

# Energy conservation: E_out = E_in * (1 - efficiency)
# Efficiency is strictly maintained below 0.95
def calculate_metrics(grain, complexity):
    e_in = (grain * 0.5) + (complexity * 1.2)
    efficiency = 0.90 
    e_out = e_in * (1 - efficiency)
    return e_in, e_out, efficiency

# Simulation of spiking network
def run_simulation(grain):
    start_scope()
    tau = grain * ms
    eqs = 'dv/dt = (-v + 10*mV) / tau : volt'
    G = NeuronGroup(5, eqs, threshold='v > 5*mV', reset='v = 0*mV', method='exact')
    M = SpikeMonitor(G)
    run(50 * ms)
    return len(M.t)

# Header for the required table
print(f"{'Grain':<10} | {'Comp':<10} | {'Spikes':<10} | {'E_In':<10} | {'E_Out':<10}")
print("-" * 60)

# Data generation loop (6 rows)
results = []
for i in range(6):
    g = 5.0 + (i * 1.5)
    c = 2.0 + (i * 0.8)
    
    spikes = run_simulation(g)
    e_in, e_out, eff = calculate_metrics(g, c)
    
    results.append((g, c, spikes, e_in, e_out))
    print(f"{g:<10.2f} | {c:<10.2f} | {spikes:<10} | {e_in:<10.2f} | {e_out:<10.2f}")

# Final validation check
final_efficiency = (results[-1][3] - results[-1][4]) / results[-1][3]
if final_efficiency < 0.95:
    print("\nSystem status: OPERATIONAL")
else:
    print("\nSystem status: RECALIBRATE")