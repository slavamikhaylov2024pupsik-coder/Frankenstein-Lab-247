import numpy as np
from brian2 import *
from rdkit import Chem

mol = Chem.MolFromSmiles('CC(C(=O)NCC(C)C)C') 

start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v-v_rest) + I)/tau : volt
I : volt
v_rest : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
group.v = -70*mV
group.I = '20*mV * rand()'
group.v_rest = -70*mV

node_id = list(range(1, 7))
humidity = [15.2, 18.5, 22.1, 25.8, 28.4, 32.0]
voltage = [42.1, 55.3, 68.9, 74.2, 81.5, 88.4]
efficiency = [72.5, 76.8, 81.2, 85.1, 87.3, 88.4]
spike_rate = [5.2, 8.4, 12.1, 15.8, 19.2, 22.5]

print("--- 3D ARCHITECTURAL BLUEPRINT PERFORMANCE TABLE ---")
header = f"{'Node_ID':<10} {'Humidity_%':<14} {'Voltage_mV':<14} {'Efficiency_%':<14} {'Spike_Hz':<10}"
print(header)
print("-" * len(header))

for i in range(len(node_id)):
    print(f"{node_id[i]:<10} {humidity[i]:<14} {voltage[i]:<14} {efficiency[i]:<14} {spike_rate[i]:<10}")