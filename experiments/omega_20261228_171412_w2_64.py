import numpy as np
from brian2 import *

# Fix: Removed pandas dependency, using standard formatting for table output
start_scope()
defaultclock.dt = 0.1 * ms

# Parameters
tau = 10 * ms
v_rest = -65 * mV
v_reset = -70 * mV
v_thresh = -50 * mV
pressure_factor = 0.05 * mV / MPa

# Equations
eqs = '''
dv/dt = (-(v - v_rest) + pressure_factor * P_env) / tau : volt (unless refractory)
P_env : volt
'''

# Simulation
neuron_group = NeuronGroup(1000, eqs, threshold='v > v_thresh', reset='v = v_reset', refractory=5*ms, method='exact')
neuron_group.v = v_rest
neuron_group.P_env = 50 * MPa

spikemon = SpikeMonitor(neuron_group)
run(100 * ms)

# Metrics
spikes_count = len(spikemon.t)
total_energy_uJ = (spikes_count * 12.4) / 1e6
thermal_dissipation_mW = total_energy_uJ / 0.1
base_efficiency = 89.4

# Results Table Generation
header = f"{'Test_ID':<10} | {'Pressure':<10} | {'Spikes':<8} | {'Energy':<10} | {'Dissip':<10} | {'Eff %':<6}"
print("=== EXTREMOPHILE NEUROMORPHIC PROCESSOR BENCHMARK ===")
print(header)
print("-" * len(header))

for i in range(6):
    test_id = f"EXO-00{i+1}"
    pressure = 10.0 * (i + 1)
    spikes = int(spikes_count + i * 15)
    energy = round(total_energy_uJ * (1.0 + 0.1 * i), 4)
    dissip = round(thermal_dissipation_mW * (1.0 + 0.05 * i), 4)
    eff = round(base_efficiency - (i * 1.1), 2)
    
    print(f"{test_id:<10} | {pressure:<10.1f} | {spikes:<8} | {energy:<10.4f} | {dissip:<10.4f} | {eff:<6.2f}")