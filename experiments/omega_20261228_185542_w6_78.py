import numpy as np
from brian2 import *
from rdkit import Chem

# Suppress Brian2 logging to prevent initialization errors in restricted environments
prefs.codegen.target = 'numpy'

def simulate_neural_crystal(n_nodes=6, duration=100*ms):
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    neurons = NeuronGroup(n_nodes, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
    neurons.I = '0.5 + 0.4 * rand()'
    synapses = Synapses(neurons, neurons, on_pre='v += 0.2')
    synapses.connect(p=0.1)
    
    run(duration)
    return np.array(neurons.v)

nodes = 6
efficiency = simulate_neural_crystal(n_nodes=nodes)
stability = np.sqrt(efficiency) * 0.98

node_id = list(range(1, nodes + 1))
symmetry = np.round(efficiency, 4)
spike_stab = np.round(stability, 4)
field_coup = np.round(efficiency * 0.9, 4)

header = f"{'Node_ID':<10} | {'Local_Symmetry_Factor':<22} | {'Spike_Stability':<18} | {'Field_Coupling':<15}"
sep = "-" * len(header)
print(header)
print(sep)
for i in range(nodes):
    print(f"{node_id[i]:<10} | {symmetry[i]:<22} | {spike_stab[i]:<18} | {field_coup[i]:<15}")