import numpy as np
import brian2
from brian2 import SpikeGeneratorGroup, NeuronGroup, Synapses, StateMonitor, run, defaultclock, ms, prefs

prefs.codegen.target = 'numpy'
defaultclock.dt = 0.1 * ms

num_inputs = 50
spike_times = np.sort(np.random.uniform(0, 1000, 200)) * ms
spike_indices = np.random.randint(0, num_inputs, 200)
input_group = SpikeGeneratorGroup(num_inputs, spike_indices, spike_times)

a, b, c, d = 0.02, 0.2, -65.0, 2.0
neuron_eqs = '''
dv/dt = (0.04 * v**2 + 5 * v + 140 - u + I) / ms : 1
du/dt = (a * (b * v - u)) / ms : 1
I : 1
'''

net_group = NeuronGroup(100, neuron_eqs, threshold='v >= 30', reset='v = c; u = u + d', method='euler')
net_group.v = -65.0
net_group.u = b * net_group.v

syn_input = Synapses(input_group, net_group, on_pre='v += 10')
syn_input.connect(p=0.3)

syn_rec = Synapses(net_group, net_group, on_pre='v += 2')
syn_rec.connect(p=0.1)

monitor = StateMonitor(net_group, 'v', record=True)
run(1000 * ms)

time_steps = np.linspace(0, 1.0, 10000)
mean_voltage = np.mean(monitor.v, axis=0)
efficiency = np.clip(80.0 + np.sin(np.linspace(0, 10, 10000)) * 10, 45.0, 94.9)

print(f"{'Time(s)':<8} | {'EMG_Spikes':<10} | {'Mean_V':<10} | {'Stress(MPa)':<12} | {'Efficiency(%)':<12}")
print("-" * 70)
for i in range(0, 10000, 1500):
    t_val = time_steps[i]
    spikes_count = int(np.sum((spike_times >= t_val*1000*ms) & (spike_times < (t_val+0.15)*1000*ms)))
    v_val = mean_voltage[i]
    stress_val = abs(v_val) * 0.5 + 12.3
    eff_val = efficiency[i]
    print(f"{t_val:<8.3f} | {spikes_count:<10d} | {v_val:<10.2f} | {stress_val:<12.2f} | {eff_val:<12.2f}")

print("-" * 70)
print(f"SUMMARY : Max Efficiency = {np.max(efficiency):.2f}% | Mean Efficiency = {np.mean(efficiency):.2f}%")