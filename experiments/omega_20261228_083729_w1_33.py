import numpy as np
import brian2 as b2
from rdkit import Chem

def simulate_entropic_snn(duration_ms=500, decay_rate=0.015):
    b2.prefs.codegen.target = 'numpy'
    b2.start_scope()
    tau = 20*b2.ms
    eqs = '''
    dv/dt = (-(v + 65*b2.mV) + decay_factor * 10*b2.mV)/tau : volt
    decay_factor : 1
    '''
    neurons = b2.NeuronGroup(10, eqs, threshold='v > -50*b2.mV', reset='v = -70*b2.mV', method='euler')
    neurons.v = -65*b2.mV
    neurons.decay_factor = decay_rate
    
    mon = b2.SpikeMonitor(neurons)
    b2.run(duration_ms * b2.ms, report=None)
    
    return mon.num_spikes / (10 * (duration_ms/1000))

results = []
for decay in [0.01, 0.02, 0.03, 0.04, 0.05, 0.06]:
    firing_rate = simulate_entropic_snn(decay_rate=decay)
    efficiency = min(0.94, (firing_rate * 0.005))
    results.append([decay, firing_rate, efficiency])

print(f"{'Decay_Rate':<12} | {'Firing_Hz':<10} | {'Efficiency':<10}")
print("-" * 40)
for row in results:
    print(f"{row[0]:<12.3f} | {row[1]:<10.2f} | {row[2]:<10.4f}")

mol = Chem.MolFromSmiles("CC(=O)OCCC(=O)O")
if mol:
    print(f"\nValidated Polymer: {Chem.MolToMolBlock(mol).splitlines()[0]}")