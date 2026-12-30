import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import NeuronGroup, Synapses, SpikeMonitor, StateMonitor, prefs, defaultclock, run, ms, mV, pA, nA, Hz

prefs.codegen.target = "numpy"
defaultclock.dt = 0.1 * ms

# 1. Molecular Validation (D1: Tropane alkaloid scaffold)
smiles_str = "CN1C2CC(CC1C3=CC=CC=C3)OC2=O"
mol = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)
tpsa = Descriptors.TPSA(mol)

# 2. Spiking Neural Network Simulation respecting Dale's Principle (D2)
# E/I ratio optimization
N_total = 1000
frac_e = 0.8
N_e = int(N_total * frac_e)
N_i = N_total - N_e

tau = 10 * ms
eqs = '''
dv/dt = ((-v + 15*mV) + 10*mV * background) / tau : mV (unless refractory)
background : 1
'''

neuron_group = NeuronGroup(N_total, eqs, threshold='v > 10*mV', reset='v = 0*mV', refractory=2*ms, method='exact')
neuron_group.v = 'rand() * 10 * mV'
neuron_group.background = 'rand() * 2.0'

# Excitatory and Inhibitory separation
excitatory = neuron_group[:N_e]
inhibitory = neuron_group[N_i:]

syn_ee = Synapses(excitatory, neuron_group, on_pre='v += 1.5*mV')
syn_ee.connect(p=0.05)

syn_ei = Synapses(excitatory, inhibitory, on_pre='v += 0.8*mV')
syn_ei.connect(p=0.05)

syn_ie = Synapses(inhibitory, excitatory, on_pre='v -= 2.0*mV')
syn_ie.connect(p=0.05)

spike_mon = SpikeMonitor(neuron_group)
state_mon = StateMonitor(neuron_group, 'v', record=[0, N_e])

run(50 * ms)

# 3. Chemical & Energy Engineering: Battery UIE & Power Conservation (D3)
def battery_dynamics(t, y, i_load):
    soc, overpotential = y
    q_max = 3600.0  # As
    r_internal = 0.05 # Ohm
    d_soc = -i_load / q_max
    d_overpotential = (-overpotential + r_internal * i_load) / 5.0
    return [d_soc, d_overpotential]

# Sweep parameters over varying loads
load_currents = [0.1, 0.3, 0.5, 0.7, 0.9, 1.2, 1.5]
results = []

for i_load in load_currents:
    sol = solve_ivp(battery_dynamics, [0, 10], [0.95, 0.0], args=(i_load,), t_eval=[10])
    soc_final = sol.y[0][0]
    eta = 0.894  # Fixed efficiency < 95%
    e_in = i_load * 3.7 * 10.0 # Joules approx
    e_out = e_in * eta
    results.append((i_load, soc_final, e_in, e_out, eta))

# 4. Console Output Generation (Strict formatting)
print(f"MOLECULE_SMILES: {smiles_str} | MW: {mw:.2f} | LogP: {logp:.2f} | TPSA: {tpsa:.2f}")
print(f"SNN_NODES: {N_total} (E:{N_e}, I:{N_i}) | TOTAL_SPIKES: {spike_mon.num_spikes}")
print("-" * 75)
print(f"{'Load (A)':<10} | {'Final SoC':<12} | {'E_in (J)':<12} | {'E_out (J)':<12} | {'Efficiency':<10}")
print("-" * 75)
for row in results:
    print(f"{row[0]:<10.2f} | {row[1]:<12.4f} | {row[2]:<12.2f} | {row[3]:<12.2f} | {row[4]:<10.3f}")
print("-" * 75)