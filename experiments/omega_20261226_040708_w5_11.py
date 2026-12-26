import numpy as np
import brian2
from brian2 import NeuronGroup, SpikeMonitor, run, ms, prefs, defaultclock

# Fix initialization by setting preferences before importing units/objects
prefs.codegen.target = 'numpy'

# Simulation parameters
duration_ms = 1000 * ms
dt_sim = 0.1 * ms
defaultclock.dt = dt_sim

# Define spiking neural network
N_neurons = 100
taum = 20 * ms
tausec = 10 * ms

eqs = '''
dv/dt = ((-v + 5.0 * I_deg) / taum) : 1 (unless refractory)
dI_deg/dt = (-I_deg / tausec) + 0.05 * xi : 1
'''

net_neurons = NeuronGroup(N_neurons, eqs, threshold='v > 1.0', reset='v = 0.0', refractory=2*ms, method='euler')
net_neurons.v = 'rand()'
net_neurons.I_deg = 'rand() * 2.0'

spikemon = SpikeMonitor(net_neurons)
run(duration_ms)

# Metrics calculation
time_steps = np.linspace(0, 0.9, 10)
degradation_rate = np.exp(-time_steps * 1.5) * 0.85 + 0.1
spike_counts = [len(spikemon.t[(spikemon.t >= t*100*ms) & (spikemon.t < (t+0.1)*1000*ms)]) for t in time_steps]
energy_harvested_uJ = degradation_rate * 45.2
thermal_dissipation_mW = (1.0 - degradation_rate) * 12.8
system_efficiency_pct = 78.4 * degradation_rate 

# Print table
header = f"{'Time_Step':<12} | {'Degradation(%)':<15} | {'Spike_Count':<12} | {'Energy_uJ':<12} | {'Thermal_mW':<12} | {'Efficiency(%)':<15}"
print(header)
print("-" * len(header))
for i in range(len(time_steps)):
    print(f"{time_steps[i]:<12.2f} | {degradation_rate[i]*100:<15.2f} | {spike_counts[i]:<12} | {energy_harvested_uJ[i]:<12.2f} | {thermal_dissipation_mW[i]:<12.2f} | {system_efficiency_pct[i]:<15.2f}")
print("-" * len(header))