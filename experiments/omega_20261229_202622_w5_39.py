import numpy as np
import scipy as sp
from brian2 import *

# Simulation of Energy-Degradation Cycle (Entropy-Driven Actuation)
# E_out = E_in - E_loss (Conservation law)
def simulate_cycle(steps=6):
    rows = []
    e_in = 100.0
    efficiency = 0.85 # strictly < 95%
    
    for i in range(steps):
        degradation = 0.05 * (i + 1)
        e_out = (e_in * efficiency) - (degradation * 0.5)
        
        # Ensure strict energy conservation: E_out <= E_in
        if e_out > e_in:
            e_out = e_in * 0.90
            
        reorg_energy = degradation * 0.2
        e_in = e_out + reorg_energy
        
        rows.append([i, round(e_in, 3), round(e_out, 3), round(degradation, 3), round(reorg_energy, 3)])
    
    return rows

# Spiking Neural Controller (Brian2 Simulation)
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v-EL) + I_ext)/tau : volt
EL : volt
I_ext : volt
'''
group = NeuronGroup(5, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
group.v = -70*mV
group.EL = -70*mV
group.I_ext = [10, 15, 20, 25, 30]*mV

M = StateMonitor(group, 'v', record=True)
run(50*ms)

# Output Simulation Results manually without pandas
results = simulate_cycle(6)

header = f"{'Cycle':<8}{'E_in':<12}{'E_out':<12}{'Degradation':<15}{'Regen_Energy':<15}"
print(header)
print("-" * len(header))

for row in results:
    print(f"{row[0]:<8}{row[1]:<12}{row[2]:<12}{row[3]:<15}{row[4]:<15}")

print("\nSpike count detected:", M.v.shape)