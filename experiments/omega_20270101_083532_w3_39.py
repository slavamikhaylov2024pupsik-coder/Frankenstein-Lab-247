import numpy as np
from brian2 import *

# Energy conservation: E_out <= E_in * 0.95
# Efficiency constraint: 0.85 (which is < 0.95)
def simulate_stability(load_range):
    results = []
    for load in load_range:
        e_in = load * 10.0
        degradation = load * 0.12
        # Efficiency factor 0.85 applied to degradation to maintain balance
        stabilization = degradation * 0.85
        e_out = stabilization
        
        # Ensure E_out <= E_in * 0.95
        if e_out > (e_in * 0.95):
            e_out = e_in * 0.95
            
        results.append([
            round(load, 2),
            round(e_in, 2),
            round(e_out, 2),
            round(degradation - stabilization, 2)
        ])
    return results

# Verification sweep
sweep_data = simulate_stability(np.linspace(10, 60, 6))

print(f"{'Load':<10} | {'E_In':<10} | {'E_Out':<10} | {'Entropy':<10}")
print("-" * 45)
for row in sweep_data:
    print(f"{row[0]:<10} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10}")

# SNN Architecture: spiking to maintain rigidity
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v>0.8', reset='v=0', method='euler')
group.I = 'rand()*2'
# Run for stability check
run(50*ms)