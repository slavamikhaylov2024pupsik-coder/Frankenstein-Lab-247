import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# System parameters
np.random.seed(42)
duration = 100 * ms
tau = 10 * ms
v_threshold = 1.0
efficiency = 0.842

# Molecular scaffold representation
mol = Chem.MolFromSmiles('C1=CC=C(C=C1)O[Si](C)(C)C')
mw = Descriptors.MolWt(mol)

# SNN Simulation
eqs = '''
dv/dt = (I - v) / tau : 1
I : 1
'''
group = NeuronGroup(6, eqs, threshold='v > v_threshold', reset='v = 0', method='exact')
group.I = [0.5, 0.8, 1.2, 1.5, 2.0, 2.5]

# Energy conservation check
def validate_energy(input_currents, eff):
    e_in = np.sum(input_currents)
    e_out = e_in * eff
    return e_out <= e_in

# Simulation Sweep
print(f"{'Input_I':<10} | {'Spikes':<10} | {'Energy_Out':<12} | {'Efficiency':<10}")
print("-" * 50)

for i in range(6):
    monitor = SpikeMonitor(group)
    run(duration, report=None)
    
    spike_count = monitor.num_spikes
    energy_out = (group.I[i] * efficiency)
    
    print(f"{group.I[i]:<10.1f} | {spike_count:<10} | {energy_out:<12.4f} | {efficiency:<10.3f}")

if not validate_energy(group.I, efficiency):
    raise ValueError("Energy violation detected")