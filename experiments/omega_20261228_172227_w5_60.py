import numpy as np
from brian2 import *

def simulate_structural_cycle(steps=6, alpha=0.85, beta=0.2):
    data = []
    structural_integrity = 50.0
    toxicity_load = 10.0
    
    print(f"{'Step':<6} | {'Toxicity_mM':<12} | {'Rigidity_Index':<15} | {'Efficiency_Score':<16}")
    print("-" * 60)
    
    for i in range(steps):
        delta_s = (alpha * toxicity_load) - (beta * (100 - structural_integrity))
        structural_integrity = np.clip(structural_integrity + delta_s, 10, 94.9)
        toxicity_load -= (structural_integrity * 0.1)
        toxicity_load = max(5.0, toxicity_load + np.random.normal(2, 0.5))
        
        eff = round(structural_integrity * 0.94, 2)
        data.append([i + 1, round(toxicity_load, 2), round(structural_integrity, 2), eff])
        
        print(f"{i+1:<6} | {data[-1][1]:<12} | {data[-1][2]:<15} | {eff:<16}")
    return data

prefs.codegen.target = 'numpy'
simulate_structural_cycle()

tau = 20*ms
eqs = '''
dv/dt = (-(v - Vr) + I) / tau : volt
I : volt
Vr : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.v = -70*mV
group.Vr = -70*mV
group.I = 'rand() * 20*mV'
run(100*ms)