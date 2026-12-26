import numpy as np
from brian2 import *

def simulate_cycle(steps=10):
    data = []
    current_mass = 100.0
    # Header for the table
    print(f"{'Step':<6} | {'Mass_mg':<10} | {'Efficiency_pct':<15} | {'Power_mW':<10}")
    print("-" * 50)
    
    for i in range(steps):
        degradation = np.random.uniform(0.5, 2.0)
        efficiency = 94.9 - (degradation * 1.5) 
        current_mass -= degradation * 0.1
        power_output = degradation * 5.5
        
        row = [i, round(current_mass, 2), round(efficiency, 2), round(power_output, 2)]
        data.append(row)
        print(f"{row[0]:<6} | {row[1]:<10} | {row[2]:<15} | {row[3]:<10}")
    return data

results = simulate_cycle(8)

# Brian2 simulation block
start_scope()
# Use explicit units and ensure compatibility
tau = 20 * ms
eqs = '''
dv/dt = (-(v - 10*mV) + 20*mV * sin(2 * pi * 50 * Hz * t)) / tau : volt
'''
# Use a simple integration method
group = NeuronGroup(1, eqs, threshold='v > 15*mV', reset='v = 0*mV', method='euler')
run(100 * ms)