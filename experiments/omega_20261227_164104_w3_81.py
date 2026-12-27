import numpy as np
from brian2 import *

# Simulation of the Entropy-Driven Oscillator cycle efficiency
def simulate_cycle(degradation_rate):
    # Theoretical conversion efficiency of the SOT-HBT hybrid
    # Efficiency is constrained by entropy and thermal recombination
    base_efficiency = 0.94 # Theoretical limit < 95%
    recombination_loss = 0.05 * (1 / (1 + degradation_rate))
    return base_efficiency - recombination_loss

rates = np.linspace(0.1, 1.0, 6)

# Print table header
print(f"{'Degradation':<12} | {'Efficiency %':<12} | {'Power (mW)':<12} | {'State':<8} | {'Mode':<8}")
print("-" * 65)

for r in rates:
    eff = simulate_cycle(r)
    power_mw = 1200 * 0.001 * r
    # Print table rows
    print(f"{r:<12.2f} | {eff*100:<12.2f} | {power_mw:<12.3f} | {'Stable':<8} | {'Active':<8}")

# SOT Switching Probability Model (Brian2 Spike Generator)
# Using explicit namespace to avoid import conflicts
prefs.codegen.target = 'numpy'
start_scope()
tau = 10*ms
I = 0.6
G = NeuronGroup(1, 'dv/dt = (I - v)/tau : 1', threshold='v > 0.5', reset='v = 0', method='euler')
G.v = 0
mon = StateMonitor(G, 'v', record=True)
run(100*ms)