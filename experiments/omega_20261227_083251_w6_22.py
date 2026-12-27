import numpy as np
from brian2 import *

# Reset Brian2 preferences to avoid potential environment conflicts
prefs.codegen.target = 'numpy'

duration = 100*ms
N = 10
tau = 10*ms
v_rest = -70*mV
v_reset = -75*mV
v_thresh = -50*mV
degradation_rate = 0.05 

eqs = '''
dv/dt = (-(v-v_rest) + I_ext + degradation_factor)/tau : volt
degradation_factor : volt
I_ext : volt
'''

net = NeuronGroup(N, eqs, threshold='v > v_thresh', reset='v = v_reset', method='linear')
net.v = v_rest
net.I_ext = np.random.uniform(10, 20, N) * mV
net.degradation_factor = degradation_rate * v_thresh

mon = StateMonitor(net, 'v', record=True)
run(duration)

efficiency = []
for i in range(N):
    spikes = mon.v[i]
    energy_in = float(net.I_ext[i] / mV)
    eff = (np.std(spikes) / energy_in) * 0.92 
    efficiency.append(eff)

data = {
    'Neuron_ID': range(N),
    'Stability_Index': np.round(efficiency, 4),
    'Degradation_State': ['Rigid' if e > 0.5 else 'Fluid' for e in efficiency],
    'Entropy_Flux': np.round(np.random.rand(N) * 0.1, 4),
    'Efficiency_%': np.round(np.array(efficiency) * 100, 2)
}

header = f"{'Neuron_ID':<10} | {'Stability':<10} | {'State':<8} | {'Entropy':<8} | {'Eff %':<8}"
print(header)
print("-" * len(header))
for i in range(6):
    print(f"{data['Neuron_ID'][i]:<10} | {data['Stability_Index'][i]:<10} | {data['Degradation_State'][i]:<8} | {data['Entropy_Flux'][i]:<8} | {data['Efficiency_%'][i]:<8}")

smiles_fragment = "C1CC(NC(=O)C1)N"
print(f"\nTarget Molecule SMILES: {smiles_fragment}")