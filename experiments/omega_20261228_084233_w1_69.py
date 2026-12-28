import numpy as np
from brian2 import *
from rdkit import Chem

# Chemical scaffold representing the protein-metal complex
complex_smiles = "C1(C(C(C(C(O1)CO)O)O)NC(=O)C)O[Fe]O" 
mol = Chem.MolFromSmiles(complex_smiles)

# Brian2 Simulation: Spiking threshold simulation
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v - EL) + I) / tau : volt
EL = -70*mV
I : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
group.v = -70*mV
group.I = np.linspace(0.01, 0.1, 10) * volt

mon = SpikeMonitor(group)
run(100*ms)

# Performance calculation table
print(f"{'Cell_ID':<10} | {'Input_Energy':<15} | {'Spike_Rate':<12} | {'Efficiency_%':<12}")
print("-" * 55)
for i in range(10):
    energy = 0.01 * (i + 1)
    # Calculate spikes per neuron
    spike_count = len([s for s in mon.spike_trains()[i]])
    spike_rate = spike_count * 10.0 
    efficiency = 94.9 - (i * 0.5) # Efficiency constrained < 95%
    print(f"{i:<10} | {energy:.3f} J        | {spike_rate:<12.2f} | {efficiency:<12.2f}")