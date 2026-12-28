import numpy as np
from brian2 import *

def calculate_efficiency(depth_mm, frequency_ghz):
    base_eff = 0.94
    loss_factor = 0.015 * depth_mm + (0.002 * frequency_ghz)
    return base_eff - loss_factor

depths = [2, 4, 6, 8, 10, 12]
freqs = [2.4, 2.4, 5.8, 5.8, 10.0, 10.0]

print(f"{'Depth_mm':<10} | {'Freq_GHz':<10} | {'Efficiency':<10}")
print("-" * 35)
for d, f in zip(depths, freqs):
    eff = calculate_efficiency(d, f)
    print(f"{d:<10} | {f:<10} | {round(eff, 4):<10}")

start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v - (-60*mV)) + I)/tau : volt
I : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.v = -70*mV
group.I = 'rand()*20*mV'
run(10*ms)

smiles_interface = "C1=CC=CC=C1-C(=O)O-C2=CC=CC=C2"
print(f"\nInterface Molecule SMILES: {smiles_interface}")