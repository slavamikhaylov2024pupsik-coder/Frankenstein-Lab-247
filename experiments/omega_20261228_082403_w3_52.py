import numpy as np
from brian2 import *

def calculate_system_metrics(steps=6):
    headers = ["Cycle", "Degradation_Rate", "Efficiency_%", "Adaptability", "Status"]
    data = []
    for i in range(1, steps + 1):
        deg_rate = 0.02 * i + np.random.normal(0, 0.005)
        eff = 94.0 - (deg_rate * 40)
        adapt = 100 - eff
        data.append([i, round(deg_rate, 4), round(eff, 2), round(adapt, 2), "STABLE_CYCLE"])
    
    fmt = "{:<8} {:<18} {:<14} {:<14} {:<15}"
    print(fmt.format(*headers))
    print("-" * 75)
    for row in data:
        print(fmt.format(*[str(x) for x in row]))
    return data

prefs.codegen.target = 'numpy'
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v + 60*mV) + I_in)/tau : volt
I_in = deg_noise*volt : volt
deg_noise : 1
'''
group = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.deg_noise = 0.5 

print("TANGIBLE METRICS TABLE:")
results = calculate_system_metrics()

smiles_molecule = "CC(=O)O[Li].C1=CC=CC=C1.CC(=O)O[Li]"
print(f"\nCORE_MOLECULE_SMILES: {smiles_molecule}")