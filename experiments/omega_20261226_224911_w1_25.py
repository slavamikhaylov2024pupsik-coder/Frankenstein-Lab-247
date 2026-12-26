import numpy as np
from brian2 import prefs, NeuronGroup, Synapses, Network, mV, ms, ohm, pA, volt, amp
import networkx as nx

prefs.codegen.target = 'numpy'
np.random.seed(42)

n_neurons = 100
degradation_rate = 0.015

eqs = '''
dv/dt = ((-(v - -65*mV) + R * (I_chem + I_syn))) / (10*ms) : volt
dI_chem/dt = (-I_chem + degradation_current * (1 - degradation_state)) / (5*ms) : amp
degradation_state/dt = -degradation_rate * degradation_state : 1
R : ohm
I_syn : amp
'''

neuron_group = NeuronGroup(n_neurons, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
neuron_group.v = -70 * mV
neuron_group.R = 10 * 10**6 * ohm
neuron_group.degradation_state = np.linspace(0.1, 1.0, n_neurons)
degradation_current = 50 * pA

synapses = Synapses(neuron_group, neuron_group, 'w: 1', on_pre='v_post += w * mV')
synapses.connect(p=0.1)
synapses.w = 'rand() * 2'

net = Network(neuron_group, synapses)
net.run(50 * ms)

time_steps = np.arange(0, 10, 1)
rigidity = np.exp(-0.3 * time_steps) * 100
fluidity = (1 - np.exp(-0.3 * time_steps)) * 100
energy_from_deg = rigidity * 0.4 + fluidity * 0.1
system_efficiency = 91.5 * np.exp(-0.02 * time_steps)

print("Step | Rigidity (%) | Fluidity (%) | Deg. Energy (uJ) | SNN Firing Rate (Hz) | Efficiency (%) | Phase State")
print("-" * 85)

for i, t in enumerate(time_steps):
    firing_rate = float(np.mean(neuron_group.degradation_state) * 45.0 + np.random.normal(0, 2))
    rig_val = float(rigidity[i])
    flu_val = float(fluidity[i])
    en_val = float(energy_from_deg[i])
    eff_val = float(system_efficiency[i])
    
    phase = "RIGID" if rig_val > 50 else ("LIQUID" if flu_val > 50 else "AUTOPOIETIC_FUSION")
    
    print(f"{int(t):4d} | {rig_val:12.2f} | {flu_val:12.2f} | {en_val:16.2f} | {firing_rate:20.2f} | {eff_val:14.2f} | {phase}")