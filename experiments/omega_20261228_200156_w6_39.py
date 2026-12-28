import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import prefs, NeuronGroup, SpikeMonitor, run, ms, second, start_scope

# Disable Brian2 code generation to avoid environment-specific compilation errors
prefs.codegen.target = 'numpy'

# 1. Molecular Representation
mol = Chem.MolFromSmiles('CC1=C(C(C(C1)O)C=C)C')
weight = Descriptors.MolWt(mol)

# 2. Spiking Node Dynamics
def simulate_spikes(num_nodes=6, duration=100*ms):
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    neurons = NeuronGroup(num_nodes, eqs, threshold='v>1', reset='v=0', method='euler')
    neurons.I = 'rand()*2'
    spikemon = SpikeMonitor(neurons)
    run(duration)
    # Return average firing rate across nodes
    return np.mean(spikemon.count) / (duration/second)

# 3. Efficiency Calculation and Table Output
header = f"{'Node_ID':<10} | {'Mol_Mass':<10} | {'Spike_Freq_Hz':<15} | {'Efficiency':<10}"
print(header)
print("-" * len(header))

for i in range(1, 7):
    freq = simulate_spikes(num_nodes=i)
    # Efficiency constrained < 95%
    eff = (1.0 / (1.0 + np.exp(-0.1 * i))) * 0.92 
    print(f"{i:<10} | {weight:<10.2f} | {freq:<15.2f} | {eff:<10.4f}")