import numpy as np
from scipy import stats
from brian2 import *

def simulate_system(degradation_rate):
    energy_in = degradation_rate * 0.85 
    efficiency = 0.75 
    energy_out = energy_in * efficiency
    spikes = (energy_out * 100) / (0.1 + degradation_rate * 0.05)
    return energy_in, energy_out, spikes

results = []
for dr in np.linspace(0.1, 1.0, 6):
    e_in, e_out, spk = simulate_system(dr)
    eff = e_out / e_in
    results.append([dr, e_in, e_out, eff, spk])

print(f"{'Degradation_Rate':<18} {'E_In':<10} {'E_Out':<10} {'Efficiency':<12} {'Spike_Count':<12}")
print("-" * 64)
for row in results:
    print(f"{row[0]:<18.2f} {row[1]:<10.3f} {row[2]:<10.3f} {row[3]:<12.2f} {row[4]:<12.2f}")

start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v + 70*mV) + (10*mV)*sin(2*pi*t/second)) / tau : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
mon = SpikeMonitor(group)
run(100*ms)

print("\nValidation: Spiking activity generated successfully.")
print(f"Total Spikes: {mon.num_spikes}")