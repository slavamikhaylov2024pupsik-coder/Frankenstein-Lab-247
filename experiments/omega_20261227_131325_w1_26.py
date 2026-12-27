import numpy as np
from brian2 import *

# Reset Brian2 preferences to avoid potential import/runtime conflicts
prefs.codegen.target = 'numpy'

# Simulation of degradation-recovery cycle
n_neurons = 100
tau = 10*ms
eqs = '''
dv/dt = (-(v + 70*mV) + I_ext + I_rad)/tau : volt
I_rad : volt
I_ext : volt
'''
group = NeuronGroup(n_neurons, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.v = -70*mV

degradation_rate = 0.042
efficiency = 0.94  # Set below 95% threshold
data = []

for cycle in range(6):
    efficiency -= degradation_rate
    radical_concentration = 1.0 - efficiency
    group.I_rad = radical_concentration * 10*mV
    
    run(100*ms)
    
    data.append([
        cycle + 1,
        round(degradation_rate * (cycle+1), 3),
        round(radical_concentration, 4),
        round(efficiency * 100, 2),
        int(n_neurons),
        round(efficiency / (1 + degradation_rate), 4)
    ])

header = f"{'Cycle':<8} | {'Degradation':<12} | {'Radical_Flux':<12} | {'Efficiency':<10} | {'Neurons':<8} | {'Stability':<10}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row[0]:<8} | {row[1]:<12} | {row[2]:<12} | {row[3]:<10} | {row[4]:<8} | {row[5]:<10}")

smiles = "CC1=C(C(=O)OCC)C2=CC(OC)=CC=C2N1C"
print(f"\nStabilized Monomer SMILES: {smiles}")