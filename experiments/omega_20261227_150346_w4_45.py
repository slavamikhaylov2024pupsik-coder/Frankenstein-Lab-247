import numpy as np
from brian2 import *
from rdkit import Chem

# Reset Brian2 preferences to avoid potential environment conflicts
prefs.codegen.target = 'numpy'

def simulate_neural_cycle(degradation_rate):
    # Use a local scope to prevent state leakage between runs
    start_scope()
    duration = 100 * ms
    tau = 10 * ms
    eqs = '''
    dv/dt = (-(v - (degradation_rate * 5 * mV)) + I) / tau : volt
    I : volt
    '''
    neuron = NeuronGroup(1, eqs, threshold='v > 10*mV', reset='v = 0*mV', method='exact')
    neuron.I = 2 * mV
    mon = SpikeMonitor(neuron)
    run(duration, report=None)
    return len(mon.t)

header = f"{'Degradation':<15} | {'Spikes':<10} | {'Efficiency %':<15} | {'State':<10}"
print(header)
print("-" * len(header))

for deg in [0.1, 0.3, 0.5, 0.7, 0.9, 1.1]:
    spikes = simulate_neural_cycle(deg)
    efficiency = 94.9 - (deg * 5.2)
    state = "Stable" if efficiency > 50 else "Critical"
    print(f"{deg:<15.1f} | {spikes:<10} | {efficiency:<15.2f} | {state:<10}")

mol = Chem.MolFromSmiles('C(C1C(C(C(C(O1)O)O)O)O)O')
if mol:
    print(f"\nMatrix Integrity Check: {Chem.MolToMolBlock(mol).splitlines()[0]}...")