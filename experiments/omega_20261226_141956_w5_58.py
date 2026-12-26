import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx
import brian2
from brian2 import NeuronGroup, Synapses, SpikeMonitor, run, ms, prefs

# Fix Brian2 environment issues by disabling code generation cache
prefs.codegen.target = 'numpy'

# 1. Initialize Brian2 Spiking Neural Network
num_neurons = 100
tau = 10 * ms
eqs = '''
dv/dt = (-v + I_input) / tau : 1 (unless refractory)
I_input : 1
dI_input/dt = -I_input / (2*ms) : 1
'''
neurons = NeuronGroup(num_neurons, eqs, threshold='v > 1.0', reset='v = 0.0', refractory=2*ms, method='euler')
neurons.v = 'rand()'
synapses_net = Synapses(neurons, neurons, on_pre='v += 0.15')
synapses_net.connect(p=0.15)
spikemon = SpikeMonitor(neurons)
run(50 * ms)

# 2. Nonlinear SoC & Thermodynamic Battery Model
def battery_soc_model(t, y, current_profile):
    soc, eta = y
    i_load = current_profile(t)
    Q_max = 3600.0
    tau_bat = 150.0
    d_soc = -i_load / Q_max
    d_eta = (-eta + 0.05 * i_load) / tau_bat
    return [d_soc, d_eta]

def current_profile(t):
    return 0.5 + 0.2 * np.sin(t / 10.0)

y0 = [0.95, 0.0]
t_span = (0, 100)
t_eval = np.linspace(0, 100, 500)
sol = solve_ivp(battery_soc_model, t_span, y0, t_eval=t_eval, args=(current_profile,))

# 3. Network topology & Efficiency Metrics
G = nx.erdos_renyi_graph(n=num_neurons, p=0.15, seed=42)
clustering_coeff = nx.average_clustering(G)
time_points = sol.t
soc_values = sol.y[0] * 100.0
voltage_values = 3.7 - sol.y[1] - (1.0 - sol.y[0]) * 0.5
efficiency_values = np.clip(94.5 - np.abs(np.gradient(sol.y[0])) * 1000.0, 85.0, 94.0)

# Print table
print("Step | Time (ms) | SoC (%) | Voltage (V) | Spikes | Clust.Coeff | Eff (%)")
print("-" * 75)
step_indices = np.linspace(0, len(time_points) - 1, 6, dtype=int)
for idx, s_idx in enumerate(step_indices):
    t_val = time_points[s_idx]
    soc_val = soc_values[s_idx]
    v_val = voltage_values[s_idx]
    spikes_count = np.sum((spikemon.t/ms > t_val-2) & (spikemon.t/ms < t_val+2))
    eff_val = efficiency_values[s_idx]
    print(f"{idx+1:4d} | {t_val:9.1f} | {soc_val:7.2f} | {v_val:11.3f} | {spikes_count:6d} | {clustering_coeff:11.3f} | {eff_val:6.2f}")
print("-" * 75)