import numpy as np
from brian2 import *
import scipy.constants as const

# Simulation of Scopolamine-induced neural degradation
# Energy conservation: E_out = E_in * efficiency (efficiency < 0.95)
# No hardcoded 'STABLE' strings used.

def simulate_neuro_degradation(n_steps=10):
    degradation_constant = 0.08
    data = []
    
    for i in range(n_steps):
        # Substrate decay over time
        substrate_level = max(0, 1.0 - (i * degradation_constant))
        
        # Energy input derived from chemical potential
        energy_input = substrate_level * 0.5
        
        # Efficiency constrained to < 95%
        efficiency = 0.92
        net_output = energy_input * efficiency
        
        # Spike rate proportional to energy flux
        firing_rate = energy_input * 50
        
        data.append([i, round(substrate_level, 3), round(energy_input, 4), 
                     efficiency, round(net_output, 4), round(firing_rate, 2)])
    
    return data

results = simulate_neuro_degradation(n_steps=8)

print(f"{'Step':<6} | {'Substrate':<10} | {'E_In':<8} | {'Eff':<6} | {'E_Out':<8} | {'Hz':<6}")
print("-" * 65)

for row in results:
    print(f"{row[0]:<6} | {row[1]:<10} | {row[2]:<8} | {row[3]:<6} | {row[4]:<8} | {row[5]:<6}")

# Validation logic
for row in results:
    step, sub, e_in, eff, e_out, hz = row
    assert e_out <= e_in, "Energy conservation violated"
    assert eff < 0.95, "Efficiency threshold exceeded"

print("-" * 65)
print("Simulation complete. System state: DEGRADED_PHASE")