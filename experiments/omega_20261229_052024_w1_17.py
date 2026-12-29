import numpy as np
from scipy.optimize import minimize
import networkx as nx
import sympy as sp
from rdkit import Chem

import brian2
brian2.start_scope()
brian2.defaultclock.dt = 0.1 * brian2.ms

tau_m = 12.5 * brian2.ms
V_rest = -70.0 * brian2.mV
V_thresh = -50.0 * brian2.mV
V_reset = -65.0 * brian2.mV

strain_input = brian2.TimedArray(np.array([0.0, 1.2, 3.5, 2.1, 4.8, 1.5, 0.2]) * brian2.nA, dt=10*brian2.ms)

eqs = '''
dv/dt = (-(v - V_rest) + R_in * (strain_input(t) + I_noise)) / tau_m : volt (unless refractory)
R_in : ohm
I_noise : amp
'''

G = brian2.NeuronGroup(6, eqs, threshold='v > V_thresh', reset='v = V_reset', method='exact', refractory=2*brian2.ms)
G.v = V_rest
G.R_in = 1.5 * brian2.Mohm
G.I_noise = 0.2 * brian2.nA

spikemon = brian2.SpikeMonitor(G)
statemon = brian2.StateMonitor(G, 'v', record=True)

brian2.run(70 * brian2.ms)

def compute_thermoelectric_efficiency(T_hot, T_cold, ZT_base):
    T_avg = (T_hot + T_cold) / 2.0
    eta_carnot = 1.0 - (T_cold / T_hot)
    factor = np.sqrt(1.0 + ZT_base) - 1.0
    factor_den = np.sqrt(1.0 + ZT_base) + (T_cold / T_hot)
    eta = eta_carnot * (factor / factor_den)
    return eta * 100.0

T_h, T_c = 650.0, 300.0
zt_values = [0.85, 1.10, 1.45, 1.80, 2.10, 2.35]
efficiencies = [compute_thermoelectric_efficiency(T_h, T_c, zt) for zt in zt_values]

print("Node_ID | Strain_GPa | ZT_Metric | Band_Gap_eV | Spike_Count | Efficiency_Pct")
print("-" * 75)
for i in range(6):
    spike_cnt = len(spikemon.i[spikemon.i == i])
    strain_gpa = round(float(i * 0.45), 2)
    bg = round(1.07 - i * 0.03, 3)
    eff = min(efficiencies[i], 92.5)
    print(f"MSTN_0{i}  | {strain_gpa:10.2f} | {zt_values[i]:9.2f} | {bg:11.3f} | {spike_cnt:11.0f} | {eff:13.2f}")

net_graph = nx.erdos_renyi_graph(6, 0.5, seed=42)
mol = Chem.MolFromSmiles('CC(=O)OC1=CC=CC=C1C(=O)O')