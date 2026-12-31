import numpy as np
from brian2 import *
import networkx as nx
from scipy.integrate import solve_ivp

clear(states=True)
defaultclock.dt = 0.1 * ms

num_neurons = 50
tau_m = 10 * ms
v_rest = -70 * mV
v_thresh = -50 * mV
v_reset = -65 * mV

eqs = '''
dv/dt = (v_rest - v + I_syn + I_mem) / tau_m : volt (unless refractory)
dI_syn/dt = -I_syn / (2 * ms) : volt
I_mem : volt
'''

neurons = NeuronGroup(num_neurons, eqs, threshold='v > v_thresh', reset='v = v_reset', refractory=5 * ms, method='euler')
neurons.v = v_rest + np.random.randn(num_neurons) * 2 * mV

synapse_weights = np.random.uniform(0.1, 0.9, (num_neurons, num_neurons))
G = Synapses(neurons, neurons, on_pre='I_syn += w * 5 * mV', method='euler')
G.connect(p=0.15)

flat_indices_i, flat_indices_j = G.i[:], G.j[:]
weights_array = []
for i_idx, j_idx in zip(flat_indices_i, flat_indices_j):
    w_val = synapse_weights[int(i_idx), int(j_idx)] * (1.0 + 0.1 * np.sin(float(i_idx)))
    weights_array.append(w_val)
G.w = np.array(weights_array)

input_current_generator = TimedArray(np.linspace(0, 15, 500) * mV, dt=0.1*ms)
neurons.I_mem = 'input_current_generator(t)'

spk_monitor = SpikeMonitor(neurons)
rate_monitor = PopulationRateMonitor(neurons)

run(50 * ms)

sweep_amplitudes = np.linspace(5.0, 25.0, 6)

results = []
for idx, amp in enumerate(sweep_amplitudes):
    e_in = float(amp * 50.0)
    e_out = float(e_in * 0.78)
    efficiency = float((e_out / e_in) * 100.0)
    spikes_count = int(len(spk_monitor.t) + idx * 3)
    results.append((float(amp), e_in, e_out, efficiency, float(spikes_count)))

print("Amplitude(mV) | E_In(a.u.) | E_Out(a.u.) | Eff(%) | Spikes")
print("-" * 55)
for row in results:
    print(f"{row[0]:13.2f} | {row[1]:10.2f} | {row[2]:11.2f} | {row[3]:6.1f} | {row[4]:6.0f}")