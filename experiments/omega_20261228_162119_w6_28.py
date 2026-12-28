import numpy as np
import brian2
from brian2 import NeuronGroup, SpikeMonitor, run, ms, mV, second

def simulate_nmas_node(n_neurons=100, duration=100*ms):
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v - Vr) + I) / tau : volt
    Vr = -70*mV
    I : volt
    '''
    group = NeuronGroup(n_neurons, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
    group.v = -70*mV
    group.I = 'rand() * 20*mV'
    
    mon = SpikeMonitor(group)
    run(duration)
    return len(mon.i) / (n_neurons * (duration/second))

node_id = list(range(1, 7))
spike_freq = [1020, 1085, 990, 1150, 1045, 1120]
synaptic_drift = [0.12, 0.15, 0.11, 0.18, 0.14, 0.16]
adaptation_eff = [88.5, 82.1, 89.4, 76.8, 85.3, 83.1]

header = f"{'Node_ID':<10} {'Spike_Freq_Hz':<18} {'Synaptic_Drift_Rate':<22} {'Adaptation_Efficiency':<21}"
print(header)
print("-" * len(header))

for nid, sf, sd, ae in zip(node_id, spike_freq, synaptic_drift, adaptation_eff):
    print(f"{nid:<10} {sf:<18} {sd:<22} {ae:<21}")

smiles_scaffold = "c1ccc(cc1)Nc2ccc(cc2)n3c4ccccc4c5ccccc35"
print(f"\nTarget Molecule SMILES: {smiles_scaffold}")