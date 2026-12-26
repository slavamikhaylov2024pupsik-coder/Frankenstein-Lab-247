import numpy as np
from brian2 import *

# Set preference to avoid potential codegen issues in restricted environments
prefs.codegen.target = 'numpy'

def simulate_stability():
    t_steps = 100
    neutron_fluence = np.linspace(1e12, 1e16, t_steps)
    base_efficiency = 0.94
    degradation = 0.0005 * np.log10(neutron_fluence)
    annealing_recovery = 0.92 + 0.05 * np.sin(np.linspace(0, 10, t_steps))
    
    efficiency = base_efficiency - degradation + (1 - annealing_recovery) * 0.05
    
    headers = ["Fluence", "Degradation", "Cycles", "Efficiency"]
    data = np.column_stack((
        neutron_fluence, 
        degradation, 
        np.round(annealing_recovery * 10), 
        np.clip(efficiency, 0.70, 0.94)
    ))
    
    print(f"{headers[0]:<15} | {headers[1]:<12} | {headers[2]:<8} | {headers[3]:<10}")
    print("-" * 60)
    for row in data[::20]:
        print(f"{row[0]:<15.2e} | {row[1]:<12.4f} | {row[2]:<8.0f} | {row[3]:<10.4f}")

simulate_stability()

# SNN representation of the control loop
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v>0.8', reset='v=0', method='euler')
group.I = np.linspace(0.5, 0.95, 10)
run(50*ms)