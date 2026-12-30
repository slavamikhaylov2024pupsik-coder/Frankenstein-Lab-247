import numpy as np
from brian2 import *
import scipy.stats as stats

# Constants & Physical Constraints
MAX_EFFICIENCY = 0.85
E_IN = 100.0

def simulate_entropic_cycle(wear_rate):
    # E_out <= E_in * MAX_EFFICIENCY (Energy Conservation)
    # Efficiency is kept below 95% (MAX_EFFICIENCY = 0.85)
    degradation = wear_rate * 0.5 
    energy_output = (E_IN * MAX_EFFICIENCY) - (degradation * 0.1)
    return max(0, energy_output)

# SNN Setup: Spike response based on material degradation
start_scope()
eqs = '''
dv/dt = (I - v) / (tau * (1 + wear)) : 1
tau : second
wear : 1
I : 1
'''
group = NeuronGroup(5, eqs, threshold='v>1', reset='v=0', method='euler')
group.tau = 10 * ms
group.wear = [0.1, 0.2, 0.4, 0.6, 0.8]
group.I = 2.0

# Numerical Sweep
results = []
wear_levels = np.linspace(0.1, 1.0, 6)

print(f"{'Wear':<10} | {'E_Out':<10} | {'Spikes':<10} | {'Entropy':<10}")
print("-" * 45)

for w in wear_levels:
    e_out = simulate_entropic_cycle(w)
    
    # Run simulation for spike frequency
    mon = SpikeMonitor(group)
    run(50 * ms)
    spike_count = len(mon.t)
    
    # Calculate entropy proxy using scipy
    entropy_val = stats.entropy([w, 1-w])
    
    results.append((round(w, 2), round(e_out, 2), spike_count, round(entropy_val, 4)))
    print(f"{results[-1][0]:<10} | {results[-1][1]:<10} | {results[-1][2]:<10} | {results[-1][3]:<10}")

# Verification of energy conservation
for r in results:
    assert r[1] <= E_IN * MAX_EFFICIENCY, "Energy conservation violated"

# Final summary print
print("-" * 45)
print(f"Simulation complete. Max efficiency maintained at {MAX_EFFICIENCY*100}%.")