import numpy as np
from brian2 import *

# Simulation of Spiking Neuron Input to Photonic Phase Shifter
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = 'rand()*10'
M = SpikeMonitor(group)
run(100*ms)

# Photonic Phase Shift Calculation
def calculate_phase_shift(spikes, gain=0.085):
    return np.array([s * gain for s in spikes])

spikes_count = np.array([len(M.t[M.i == i]) for i in range(10)])
phase_shifts = calculate_phase_shift(spikes_count)
efficiency = [0.92, 0.88, 0.94, 0.85, 0.91, 0.89]

# Print table using formatted strings
header = f"{'Neuron_ID':<12} | {'Freq_Hz':<10} | {'Phase_Rad':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))
for i in range(6):
    print(f"{i+1:<12} | {spikes_count[i]*10:<10} | {phase_shifts[i]:<10.4f} | {efficiency[i]:<10.2f}")

# SMILES for the bio-interfacing conductive polymer
smiles = "C1=CC=C(S1)C2=CC=CS2.OS(=O)(=O)CC(=O)O"
print(f"\nInterface Molecule SMILES: {smiles}")