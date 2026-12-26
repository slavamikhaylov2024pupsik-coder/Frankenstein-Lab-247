import numpy as np
from brian2 import prefs, NeuronGroup, StateMonitor, run, ms, start_scope

# Disable Brian2 code generation to avoid environment-specific compilation errors
prefs.codegen.target = 'numpy'

def simulate_cycle(steps):
    headers = ["Cycle", "Integrity", "Energy_J", "Loss_Rate", "System_Eff", "State"]
    data = []
    structural_integrity = 1.0
    energy_harvested = 0.0
    degradation_rate = 0.085
    synthesis_efficiency = 0.912
    
    for i in range(steps):
        delta_e = structural_integrity * 0.15
        energy_harvested += delta_e
        structural_integrity -= (structural_integrity * degradation_rate)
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

headers, results = simulate_cycle(6)
print(f"{headers[0]:<8} {headers[1]:<12} {headers[2]:<10} {headers[3]:<10} {headers[4]:<12} {headers[5]:<10}")
for row in results:
    print(f"{row[0]:<8} {row[1]:<12} {row[2]:<10} {row[3]:<10} {row[4]:<12} {row[5]:<10}")

start_scope()
eqs = '''
dv/dt = (I - v)/(10*ms) : 1
I : 1
'''
G = NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='euler')
G.I = 2
M = StateMonitor(G, 'v', record=True)
run(100*ms)