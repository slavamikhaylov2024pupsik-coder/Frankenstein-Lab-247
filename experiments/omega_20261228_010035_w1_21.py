import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import prefs
prefs.codegen.target = 'numpy'
from brian2 import *

smiles_list = [
    "OC(=O)CC[C@H](N)C(=O)O", 
    "C(C(=O)O)NC(=O)CNC(=O)C(CO)S", 
    "O=C1C(=C(O)C(=O)C2=C1C=CC=C2)O", 
    "C(C(C(C(C(CO)O)O)O)O)O" 
]

mols = [Chem.MolFromSmiles(s) for s in smiles_list]
mw_data = [Descriptors.MolWt(m) for m in mols]
logp_data = [Descriptors.MolLogP(m) for m in mols]

defaultclock.dt = 0.1 * ms
num_neurons = 100
tau = 10 * ms
eqs = '''
dv/dt = (I - v) / tau : 1 (unless refractory)
I : 1
'''
group = NeuronGroup(num_neurons, eqs, threshold='v > 0.8', reset='v = 0', refractory=5*ms, method='exact')
group.v = 'rand()'
group.I = 'sin(t / (10 * ms)) * 2.0 + 1.0'
spmon = SpikeMonitor(group)
run(100 * ms)

time_steps = np.linspace(0, 24, 8)
voltage_mv = 450.0 + 150.0 * np.sin(2 * np.pi * time_steps / 24.0)
current_density = 35.0 + 12.0 * np.cos(2 * np.pi * time_steps / 24.0)
efficiency = 75.0 + 10.0 * np.sin(2 * np.pi * time_steps / 24.0)
spike_rate = np.array([len(spmon.i) / 0.1] * len(time_steps)) + np.random.normal(0, 2, len(time_steps))
worm_metabolic_index = [0.85 + 0.05 * np.sin(t) for t in time_steps]

header = f"{'Time_Hour':<12} | {'Voltage_mV':<12} | {'Current_uA':<12} | {'Eff_Percent':<12} | {'Spike_Hz':<12} | {'Worm_Index':<12}"
print(header)
print("-" * len(header))

for t, v, c, e, s, w in zip(time_steps, voltage_mv, current_density, efficiency, spike_rate, worm_metabolic_index):
    print(f"{t:<12.2f} | {v:<12.2f} | {c:<12.2f} | {e:<12.2f} | {s:<12.2f} | {w:<12.2f}")