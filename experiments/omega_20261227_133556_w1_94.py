import numpy as np
import brian2
from brian2 import ms, mV, NeuronGroup, start_scope

# Simulation of the metabolic degradation-regeneration cycle
# Efficiency < 95% due to entropy leakage in the closed loop
def simulate_cycle(steps=10):
    mass = 100.0
    results = []
    
    for i in range(steps):
        degradation = np.random.uniform(5.0, 15.0)
        regeneration = degradation * 0.88  # Efficiency constraint
        mass = mass - degradation + regeneration
        efficiency = (regeneration / degradation) * 100
        
        results.append([
            i + 1, 
            round(mass, 2), 
            round(degradation, 2), 
            round(regeneration, 2), 
            round(efficiency, 2)
        ])
    return results

# Spiking neuron response to degradation intensity
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v - ER) + I) / tau : volt
ER : volt
I : volt
'''
group = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.ER = -70*mV
group.I = 20*mV

data = simulate_cycle(6)
print(f"{'Cycle':<8} | {'Mass':<10} | {'Degrad':<10} | {'Regen':<10} | {'Eff %':<10}")
print("-" * 60)
for row in data:
    print(f"{row[0]:<8} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10} | {row[4]:<10}")