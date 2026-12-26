import numpy as np
from scipy.optimize import minimize
import brian2
from brian2 import NeuronGroup, SpikeMonitor, DefaultClock, run, ms

def simulate_degradation_cycle(flux_density, temp_K):
    k_B = 1.380649e-23
    activation_energy = 0.45 * 1.60218e-19
    ion_mobility = np.exp(-activation_energy / (k_B * temp_K)) * 1e4
    lidt_base = 12.5
    lidt_effective = lidt_base * (1.0 - 0.05 * np.log(flux_density + 1.0))
    de = 92.5 - 2.1 * (flux_density / lidt_effective)
    return max(de, 40.0), lidt_effective, ion_mobility

fluxes = [1.0, 2.5, 5.0, 7.5, 10.0, 12.5, 15.0]
temps = [233.0, 250.0, 280.0, 310.0, 330.0, 345.0, 353.0]

results = []
for f, t in zip(fluxes, temps):
    de_val, lidt_val, mobility = simulate_degradation_cycle(f, t)
    results.append((f, t, round(de_val, 2), round(lidt_val, 2), round(mobility, 6)))

print(f"{'Flux':<10} | {'Temp':<10} | {'DE%':<10} | {'LIDT':<10} | {'Mobility':<10}")
print("-" * 65)
for row in results:
    print(f"{row[0]:<10} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10} | {row[4]:<10}")

brian2.prefs.codegen.target = 'numpy'
DefaultClock.dt = 0.1 * ms
eqs = '''
dv/dt = (I_in - v) / (5.0 * ms) : 1
I_in : 1
'''
neurons = NeuronGroup(2, eqs, threshold='v > 0.8', reset='v = 0.0', method='euler')
neurons.I_in = [1.2, 0.9]
monitor = SpikeMonitor(neurons)

run(50 * ms)
print(f"\n--- NEUROMORPHIC CONTROL: {len(monitor.i)} SPIKES GENERATED IN STABLE CYCLE ---")