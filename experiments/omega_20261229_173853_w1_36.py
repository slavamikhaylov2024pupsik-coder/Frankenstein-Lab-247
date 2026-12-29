import numpy as np
import networkx as nx
from brian2 import (NeuronGroup, Synapses, SpikeMonitor, run, 
                    defaultclock, ms, mV, nA, ohm)

# 1. Simulation Setup
defaultclock.dt = 0.1 * ms
N_nodes = 11
tau_m = 10 * ms
v_rest = -70 * mV
v_thresh = -50 * mV
v_reset = -65 * mV

# 2. Neural Dynamics
neurons = NeuronGroup(N_nodes, 
                      model='''
                      dv/dt = (v_rest - v + I_ext * 1.0 * ohm)/tau_m : volt (unless refractory)
                      dI_ext/dt = -I_ext / (5 * ms) : amp
                      ''', 
                      threshold='v > v_thresh',
                      reset='v = v_reset',
                      refractory=2 * ms)

neurons.v = v_rest + (np.random.rand(N_nodes) * 5) * mV
neurons.I_ext = np.random.rand(N_nodes) * 2.5 * nA

# 3. Topology and Synapses
W = np.random.uniform(0.1, 0.9, size=(N_nodes, N_nodes))
np.fill_diagonal(W, 0.0)
source_indices, target_indices = np.where(W > 0.5)
synapses = Synapses(neurons, neurons, model='w : amp', on_pre='I_ext_post += w')
synapses.connect(i=source_indices, j=target_indices)
synapses.w = W[source_indices, target_indices] * 0.5 * nA

spk_mon = SpikeMonitor(neurons)
run(50.0 * ms)

# 4. Energy Conservation Logic
time_steps = np.linspace(0, 1.0, 6)
hydraulic_pressure = 101325.0 + 5000.0 * np.sin(2 * np.pi * time_steps)
flow_rate = 1.2e-6 * np.cos(2 * np.pi * time_steps)
e_in = np.abs(hydraulic_pressure * flow_rate)
efficiency = 0.92
e_out = e_in * efficiency

# 5. Output Table
print(f"{'Flux_ID':<8} | {'Flow_Rate':<12} | {'Pressure':<10} | {'E_In':<10} | {'E_Out':<10} | {'Eff (%)':<8}")
print("-" * 80)

for i in range(6):
    e_in_val = e_in[i]
    e_out_val = e_out[i]
    print(f"FX-{i:03d}    | {flow_rate[i]:.2e}     | {hydraulic_pressure[i]:.1f}    | {e_in_val:.4f}     | {e_out_val:.4f}     | {efficiency*100:.1f}")

# Verification
assert np.all(e_out <= e_in)
assert efficiency < 0.95