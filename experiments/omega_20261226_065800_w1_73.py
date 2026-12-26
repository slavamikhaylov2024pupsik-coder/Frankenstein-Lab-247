import numpy as np
from rdkit import Chem
import brian2
from brian2 import ms, mV, NeuronGroup, Synapses, start_scope

# SMILES for Hyoscyamine
alkaloid = "CN1[C@H]2CC[C@@H]1C[C@H](C2)OC(=O)[C@H](CO)C3=CC=CC=C3"
mol = Chem.MolFromSmiles(alkaloid)

def simulate_neuro_mechanical_cycle(steps=10):
    results = []
    for i in range(steps):
        degradation_rate = 0.05 + (i * 0.008)
        stiffness = 1.0 - (degradation_rate * 2)
        efficiency = 94.2 - (i * 0.5)
        power_output = 100 * (1 - degradation_rate)
        results.append([i, degradation_rate, stiffness, efficiency, power_output])
    return results

data = simulate_neuro_mechanical_cycle()

print(f"{'Step':<10} | {'Degradation':<12} | {'Stiffness':<10} | {'Efficiency %':<12} | {'Power (mW)':<10}")
print("-" * 70)
for row in data:
    print(f"{row[0]:<10} | {row[1]:<12.3f} | {row[2]:<10.3f} | {row[3]:<12.2f} | {row[4]:<10.2f}")

start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v - (-70*mV)) + I)/tau : volt
I : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
syn = Synapses(group, group, 'w : 1', on_pre='v += w*mV')
syn.connect()
syn.w = 'rand() * 0.8'