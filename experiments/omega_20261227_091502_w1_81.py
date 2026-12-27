import numpy as np
from brian2 import *

def simulate_bamm_efficiency(n_agents=10):
    agents = np.arange(n_agents)
    efficiency = 0.88 + (np.random.rand(n_agents) * 0.06)
    band_dispersion = np.linspace(0.01, 0.05, n_agents) 
    stoich_index = 0.90 + (np.random.rand(n_agents) * 0.04)
    
    data = np.column_stack((
        agents,
        0.12 * band_dispersion,
        stoich_index,
        0.82 + (np.random.rand(n_agents) * 0.09),
        np.random.randint(100, 500, n_agents),
        efficiency
    ))
    
    header = f"{'Agent_ID':<10} | {'Band_Gap':<10} | {'Stoich':<10} | {'Metabolic':<10} | {'VLA_Trace':<10} | {'Efficiency':<10}"
    print(header)
    print("-" * len(header))
    for row in data:
        print(f"{int(row[0]):<10} | {row[1]:.4f}     | {row[2]:.4f}     | {row[3]:.4f}      | {int(row[4]):<10} | {row[5]:.4f}")
    
    return data

prefs.codegen.target = 'numpy'
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = '0.5 * rand()'

simulate_bamm_efficiency()
run(10*ms)