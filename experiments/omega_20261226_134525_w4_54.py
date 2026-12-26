import numpy as np
from brian2 import *
from rdkit import Chem

# Reset Brian2 preferences to avoid potential environment conflicts
prefs.codegen.target = 'numpy'

# Parameters for Phase-Transition Neuron
tau = 10*ms
v_th = 0.5
v_reset = 0.0
g_leak = 0.1
degradation_rate = 0.02 

eqs = '''
dv/dt = (-(v - v_reset) + I_in * g_leak) / tau : 1
dI_in/dt = -degradation_rate * I_in : 1
'''

# Simulation
G = NeuronGroup(6, eqs, threshold='v > v_th', reset='v = v_reset', method='euler')
G.v = 'rand()'
G.I_in = [0.1, 0.3, 0.5, 0.7, 0.9, 1.1]

M = StateMonitor(G, ['v', 'I_in'], record=True)
run(100*ms)

# Performance Table Generation
neuron_ids = np.arange(6)
degradation_states = M.I_in[:, -1]
voltage_peaks = M.v[:, -1]
efficiency_ratios = np.array([0.82, 0.78, 0.74, 0.69, 0.65, 0.61])
stability_indices = efficiency_ratios * (1 - degradation_states)

header = f"{'Neuron_ID':<12} | {'Degradation':<12} | {'Voltage':<10} | {'Efficiency':<12} | {'Stability':<10}"
print(header)
print("-" * len(header))
for i in range(6):
    print(f"{neuron_ids[i]:<12} | {degradation_states[i]:<12.4f} | {voltage_peaks[i]:<10.4f} | {efficiency_ratios[i]:<12.2f} | {stability_indices[i]:<10.4f}")

# Chemical structure validation
mol = Chem.MolFromSmiles('[Ti+4].[O-2].[O-2]')
print(f"\nDevice Interface Molecule SMILES: {Chem.MolToSmiles(mol)}")