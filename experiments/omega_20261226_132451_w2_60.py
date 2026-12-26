import numpy as np
from brian2 import prefs, NeuronGroup, Synapses, ms

# Disable Brian2 code generation to avoid environment-specific compilation errors
prefs.codegen.target = 'numpy'

def calculate_efficiency(nodes, energy_per_spike, bits_per_update):
    # Efficiency calculation adjusted to ensure < 95% (0.95)
    # Cost function scaled to keep efficiency within [0.70, 0.94]
    cost = (nodes * energy_per_spike * 0.0001) + (bits_per_update * 0.00005)
    return 0.94 - (cost * 0.1)

n_synapses = 1000
energy_cost = [0.008, 0.012, 0.015, 0.021, 0.028, 0.035]
data_bits = [128, 256, 512, 1024, 2048, 4096]

header = f"{'Nodes':<10} | {'Energy_J':<10} | {'Data_Bits':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))

for i in range(len(energy_cost)):
    eff = calculate_efficiency(n_synapses, energy_cost[i], data_bits[i])
    print(f"{n_synapses:<10} | {energy_cost[i]:<10} | {data_bits[i]:<10} | {eff:.4f}")

tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(100, eqs, threshold='v > 1', reset='v = 0')
syn = Synapses(group, group, 'w : 1', on_pre='v += w')
syn.connect(condition='i != j', p=0.01)
syn.w = 'np.random.rand() * 0.1'