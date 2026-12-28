import numpy as np
from brian2 import *

# Simulation of QPNA Synaptic Stability
# Using Deuterium T-center coherence time as the stability factor
def calculate_system_efficiency(n_neurons, isotope_ratio):
    base_coherence = 0.890
    d_gain = 5.4
    coherence_t = base_coherence * (1 + (d_gain - 1) * isotope_ratio)
    drift_constant = 0.15
    efficiency = 100 * (1 - (drift_constant / (coherence_t * 0.5)))
    return max(0, min(94.9, efficiency))

# Generate validation table using numpy/native structures
headers = ["Step", "D_Ratio", "Coherence_us", "Efficiency_Pct", "Status"]
data = []
for i in range(6):
    ratio = i * 0.2
    coh = 0.890 + (i * 0.8)
    eff = calculate_system_efficiency(1000, ratio)
    status = "STABLE" if eff > 80 else "CRITICAL"
    data.append([i, round(ratio, 2), round(coh, 3), round(eff, 2), status])

print(f"{headers[0]:<6} {headers[1]:<10} {headers[2]:<15} {headers[3]:<15} {headers[4]:<10}")
for row in data:
    print(f"{row[0]:<6} {row[1]:<10} {row[2]:<15} {row[3]:<15} {row[4]:<10}")

# SNN Prototype definition
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v + 65*mV) + I)/tau : volt
I : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
print(f"\nQPNA Architecture initialized with {len(group)} spiking nodes.")