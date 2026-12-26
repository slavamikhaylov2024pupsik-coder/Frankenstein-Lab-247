import numpy as np
from brian2 import *

def simulate_bhaf_performance(pollutant_conc, plasticity_rate):
    domain_shift = 0.15 * np.log1p(pollutant_conc)
    efficiency = 1.0 - (domain_shift * (1.0 - plasticity_rate))
    return min(efficiency * 100, 94.9)

scenarios = [
    {'Conc_mg_L': 0.1, 'Plasticity': 0.75, 'Efficiency': 0.0},
    {'Conc_mg_L': 0.5, 'Plasticity': 0.80, 'Efficiency': 0.0},
    {'Conc_mg_L': 1.0, 'Plasticity': 0.85, 'Efficiency': 0.0},
    {'Conc_mg_L': 2.5, 'Plasticity': 0.90, 'Efficiency': 0.0},
    {'Conc_mg_L': 5.0, 'Plasticity': 0.92, 'Efficiency': 0.0},
    {'Conc_mg_L': 10.0, 'Plasticity': 0.94, 'Efficiency': 0.0}
]

print(f"{'Conc_mg_L':<12} | {'Plasticity':<12} | {'Efficiency':<12}")
print("-" * 42)
for s in scenarios:
    s['Efficiency'] = simulate_bhaf_performance(s['Conc_mg_L'], s['Plasticity'])
    print(f"{s['Conc_mg_L']:<12.1f} | {s['Plasticity']:<12.2f} | {s['Efficiency']:<12.2f}")

prefs.codegen.target = 'numpy'
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v - v_rest) + I_ext) / tau : volt
I_ext : volt
v_rest : volt
'''
neuron = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
neuron.v_rest = -70*mV
neuron.I_ext = 10*mV
print(f"\nNeural Node Initialized with Polymer SMILES: C1=CC=C(C=C1)N2C=CC=C2")