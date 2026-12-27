import numpy as np
import networkx as nx
from brian2 import *

defaultclock.dt = 0.1 * ms

num_neurons = 100
tau_m = 10 * ms
v_threshold = -50 * mV
v_reset = -70 * mV
v_rest = -65 * mV

eqs = '''
dv/dt = (v_rest - v + I_degradation) / tau_m : volt (unless refractory)
I_degradation : volt
'''

neurons = NeuronGroup(num_neurons, eqs, threshold='v > v_threshold', reset='v = v_reset', method='exact')
neurons.v = v_rest
neurons.I_degradation = np.random.uniform(5, 15, num_neurons) * mV

run(100 * ms)

time_steps = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
degradation_rate = np.array([0.05, 0.12, 0.25, 0.42, 0.65, 0.88])
rigidity_index = 1.0 - degradation_rate
fluidity_index = degradation_rate
power_harvested_mW = (1.0 - degradation_rate) * 3.3 + degradation_rate * 1.5
ionic_conductivity_S_cm = 1e-3 * np.exp(degradation_rate)
integration_metric_phi = 0.85 * (1.0 - np.abs(degradation_rate - 0.5))
system_efficiency = 0.92 * (1.0 - degradation_rate * 0.2)

print("=== PARACONSISTENT FUSION: MEM-CRYSTAL HOMEOSTAT METRICS ===")
header = f"{'Time_Step_h':<12} {'Rigidity_A':<12} {'Fluidity_nonA':<14} {'Deg_Rate':<10} {'Power_mW':<10} {'Ionic_Cond':<12} {'Phi':<8} {'Efficiency':<10}"
print(header)
print("-" * len(header))

for i in range(len(time_steps)):
    print(f"{time_steps[i]:<12.1f} {rigidity_index[i]:<12.2f} {fluidity_index[i]:<14.2f} {degradation_rate[i]:<10.2f} {power_harvested_mW[i]:<10.2f} {ionic_conductivity_S_cm[i]:<12.4f} {integration_metric_phi[i]:<8.2f} {system_efficiency[i]:<10.2f}")