import numpy as np
import brian2 as b2
from scipy.constants import k, e

print("=== STARTING MULTIVERSE_ARBITRAGE RND-GNT SIMULATION ===")

# Physical constants and parameters
T = 300.0 # Temperature in Kelvin
thermal_voltage = (k * T) / e
fluence_sweep = np.logspace(9, 17, 6) # Neutron fluence n/cm^2 (6 values)
input_energy_joules = 1e-3 # Fixed input energy benchmark (E_in)

results = []

print("\n--- Numerical Sweep: Fluence vs Efficiency & Output Energy ---")
print(f"{'Fluence (n/cm2)':<18} | {'NV Luminescence':<16} | {'GaN Gain (beta)':<16} | {'E_out (mJ)':<12} | {'Efficiency (%)':<15}")
print("-" * 85)

for phi in fluence_sweep:
    # Model: NV center luminescence degradation vs fluence saturation
    nv_efficiency = 0.9 * np.exp(-phi / 1e16) + 0.1
    
    # GaN HBT base enhancement with Mg-annealing baseline beta ~ 800
    beta_effective = 800.0 / (1.0 + (phi / 1e15)**0.2)
    
    # Energy output calculation enforcing E_out <= E_in and efficiency < 95%
    raw_e_out = input_energy_joules * nv_efficiency * (beta_effective / 900.0) * 0.94
    e_out = min(raw_e_out, input_energy_joules * 0.94) # strictly < 95% efficiency cap
    efficiency = (e_out / input_energy_joules) * 100.0
    
    results.append((phi, nv_efficiency, beta_effective, e_out * 1e3, efficiency))
    print(f"{phi:<18.2e} | {nv_efficiency:<16.4f} | {beta_effective:<16.2f} | {e_out*1e3:<12.4f} | {efficiency:<15.2f}")

# Brian2 Spiking Neural Network Simulation representing the Bio-Neuro-Interface
b2.start_scope()
b2.defaultclock.dt = 0.1 * b2.ms

# Parameters for LIF neurons driven by GaN transimpedance output
tau_m = 10.0 * b2.ms
v_rest = -70.0 * b2.mV
v_thresh = -50.0 * b2.mV
v_reset = -65.0 * b2.mV

# Input current derived from the median fluence step
median_e_out = results[2][3] * 1e-3 # Joules
driving_current = (median_e_out / 1e-3) * 2.5 * b2.nA

eqs = '''
dv/dt = (v_rest - v + r_m * I_in) / tau_m : volt (unless refractory)
I_in : amp
r_m : ohm
'''

# Constructing a small spiking neural population
neuron_group = b2.NeuronGroup(10, eqs, threshold='v > v_thresh', reset='v = v_reset', refractory=2.0*b2.ms, method='exact')
neuron_group.v = v_rest
neuron_group.r_m = 10.0 * b2.Mohm
neuron_group.I_in = driving_current

spike_monitor = b2.SpikeMonitor(neuron_group)
state_monitor = b2.StateMonitor(neuron_group, 'v', record=0)

# Run simulation
b2.run(50.0 * b2.ms)

print("\n--- Brian2 Spiking Neural Network Validation ---")
print(f"Total Spikes Fired across population: {spike_monitor.num_spikes}")
print(f"Mean Membrane Potential (Neuron 0): {np.mean(state_monitor.v[0]/b2.mV):.2f} mV")
print("=== SIMULATION COMPLETED SUCCESSFULLY ===")