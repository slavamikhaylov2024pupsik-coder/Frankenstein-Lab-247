import numpy as np
from scipy.integrate import solve_ivp
from brian2 import prefs, defaultclock
prefs.codegen.target = 'numpy'
defaultclock.dt = 0.1 * 10**-3 * 1000

import networkx as nx

SMILES_CORE = "O=C(OCC1=CC=CC=C1)C2=CC=CS2" 

def calculate_system_dynamics():
    time_steps = np.linspace(0, 10, 10)
    efficiency = []
    surface_participation = []
    
    for t in time_steps:
        p_s = 0.03 * np.exp(-0.05 * t) + 0.01 * np.sin(t)
        eta = 92.5 - (p_s * 100) - (t * 0.15)
        if eta > 94.5:
            eta = 94.49
        
        surface_participation.append(p_s)
        efficiency.append(eta)
        
    return time_steps, surface_participation, efficiency

t_steps, p_s_vals, eff_vals = calculate_system_dynamics()

from brian2 import NeuronGroup, Synapses, SpikeMonitor, StateMonitor, run

tau = 10 * 10**-3 * 1000
eqs = '''
dv/dt = (-v + R_m * I_in) / tau : 1 (unless refractory)
I_in : 1
R_m : 1
'''
neurons = NeuronGroup(5, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
neurons.v = 0.0
neurons.R_m = 1.5
neurons.I_in = 'i * 0.2 + 0.1'

spike_mon = SpikeMonitor(neurons)
state_mon = StateMonitor(neurons, 'v', record=True)

run(50 * 10**-3 * 1000)

steps = np.arange(1, 7)
time_ms = t_steps[:6] * 10
surface_part = p_s_vals[:6]
inductance = [4.7] * 6
spike_counts = []
for i in range(6):
    if i < 5:
        spike_counts.append(int(np.sum(spike_mon.i == i)))
    else:
        spike_counts.append(0)
efficiency_pct = eff_vals[:6]

print("=== DIIC-SENSOR MULTIVERSE ARBITRAGE EXECUTION REPORT ===")
print(f"Core Molecule SMILES: {SMILES_CORE}")
print(f"{'Step':<6} | {'Time_ms':<10} | {'Surface_p_s':<12} | {'Ind_nH':<8} | {'Spikes':<8} | {'Eff_%':<8}")
print("-" * 62)
for s, tm, sp, ind, sc, ef in zip(steps, time_ms, surface_part, inductance, spike_counts, efficiency_pct):
    print(f"{s:<6} | {tm:<10.2f} | {sp:<12.5f} | {ind:<8.1f} | {sc:<8} | {ef:<8.2f}")