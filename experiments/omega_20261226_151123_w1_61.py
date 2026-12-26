import numpy as np
from brian2 import *

def simulate_stiffness_cycle(steps=10):
    data = []
    current_stiffness = 100.0
    data.append(["Step", "Stiffness_GPa", "Entropy_Rate", "Efficiency_Pct"])
    
    for i in range(steps):
        degradation = np.random.uniform(0.05, 0.15)
        current_stiffness += (degradation * 50) 
        efficiency = 94.0 - (degradation * 100)
        data.append([i, round(current_stiffness, 2), round(degradation, 4), round(efficiency, 2)])
        if current_stiffness > 200:
            current_stiffness = 50.0
    return data

results = simulate_stiffness_cycle(6)

for row in results:
    print(f"{str(row[0]):<6} | {str(row[1]):<15} | {str(row[2]):<14} | {str(row[3]):<14}")

prefs.codegen.target = 'numpy'
start_scope()
eqs = '''
dv/dt = (I - v) / (10*ms) : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = 'i/10'
run(10*ms)