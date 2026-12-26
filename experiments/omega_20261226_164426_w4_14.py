import numpy as np
from brian2 import *

# Constants for the degradation-synthesis cycle
n_cycles = 10
degradation_rate = 0.085
synthesis_efficiency = 0.912

def simulate_cycle(steps):
    # Using lists to store data since pandas is unavailable
    headers = ["Cycle", "Integrity", "Energy_J", "Loss_Rate", "System_Eff", "State"]
    data = []
    structural_integrity = 1.0
    energy_harvested = 0.0
    
    for i in range(steps):
        # Physical degradation releases energy
        delta_e = structural_integrity * 0.15
        energy_harvested += delta_e
        structural_integrity -= (structural_integrity * degradation_rate)
        
        # Synthesis recovers structure
        recovery = energy_harvested * synthesis_efficiency
        structural_integrity += (recovery * 0.5)
        
        state = "Fluidic" if structural_integrity < 0.8 else "Rigid"
        data.append([
            i + 1, 
            round(structural_integrity, 4), 
            round(energy_harvested, 3), 
            round(degradation_rate, 3), 
            round(synthesis_efficiency, 3), 
            state
        ])
    return headers, data

# Run simulation and print table
headers, results = simulate_cycle(6)
print(f"{headers[0]:<8} {headers[1]:<12} {headers[2]:<10} {headers[3]:<10} {headers[4]:<12} {headers[5]:<10}")
for row in results:
    print(f"{row[0]:<8} {row[1]:<12} {row[2]:<10} {row[3]:<10} {row[4]:<12} {row[5]:<10}")

# SNN integration for control logic
start_scope()
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
tau : second
'''
G = NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='euler')
G.tau = 10*ms
M = StateMonitor(G, 'v', record=True)
run(100*ms)