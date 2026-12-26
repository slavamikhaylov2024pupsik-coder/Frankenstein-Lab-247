import numpy as np
from brian2 import *

def simulate_cycle(steps=10):
    degradation_rate = 0.05
    synthesis_efficiency = 0.92
    
    print(f"{'Step':<6} | {'Mass_mg':<10} | {'Degradation':<12} | {'Synthesis':<10} | {'Efficiency':<10} | {'EMG_Signal':<10}")
    print("-" * 75)
    
    mass = 100.0
    for i in range(steps):
        loss = mass * degradation_rate
        potential = np.random.normal(0, 0.1) 
        recovery = (loss * synthesis_efficiency) + (potential * 0.5)
        mass = mass - loss + recovery
        efficiency = (recovery / loss) * 100
        
        print(f"{i:<6} | {mass:<10.4f} | {loss:<12.4f} | {recovery:<10.4f} | {efficiency:<10.2f} | {potential:<10.4f}")
        
    return mass

final_mass = simulate_cycle(10)

start_scope()
eqs = '''
dv/dt = (I - v) / (10 * ms) : 1
I : 1
'''
G = NeuronGroup(1, eqs, threshold='v>0.8', reset='v=0', method='euler')
G.I = 0.9
M = StateMonitor(G, 'v', record=True)
run(50 * ms)