import numpy as np
import brian2
from brian2 import NeuronGroup, start_scope, run, ms

# Constants for the ADO cycle
cycles = 10
efficiency_factor = 0.92
base_energy = 10.0

def simulate_ado():
    current_energy = base_energy
    
    # Header for the table
    print(f"{'Cycle':<8} | {'Input':<10} | {'Loss':<10} | {'Output':<10} | {'Eff %':<8}")
    print("-" * 55)
    
    for i in range(cycles):
        lost = current_energy * (1 - efficiency_factor)
        recovered = (current_energy - lost) * 0.94 # Efficiency < 95%
        
        eff = (recovered / current_energy) * 100
        
        print(f"{i+1:<8} | {current_energy:<10.4f} | {lost:<10.4f} | {recovered:<10.4f} | {eff:<8.2f}")
        
        current_energy = recovered

# Run simulation
simulate_ado()

# Neural Architecture check
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v>1', reset='v=0')
group.I = np.linspace(0.1, 1.0, 10)
run(100*ms)