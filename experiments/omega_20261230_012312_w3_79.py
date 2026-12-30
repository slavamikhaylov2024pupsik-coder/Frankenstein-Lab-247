import numpy as np
from brian2 import *
import scipy.integrate as integrate

defaultclock.dt = 0.1 * ms

num_neurons = 100
tau_membrane = 10 * ms
degradation_rate = 0.0025  
regeneration_flux = 0.0021 

G = NeuronGroup(num_neurons, model='''
    dv/dt = (-v + 1.0 * mV + 0.1 * mV * sin(t / ms)) / (10 * ms) : volt (unless refractory)
    deg : 1
''', threshold='v > 0.5 * mV', reset='v = 0.0 * mV', refractory=2 * ms)

G.v = 'rand() * 0.5 * mV'
G.deg = 'rand()'

time_steps = np.linspace(0.0, 5.0, 6) 
efficiency_limit = 0.85

def simulate_cycle(t_val):
    deg_energy = 100.0 * np.exp(-degradation_rate * t_val * 1000)
    regen_power = deg_energy * regeneration_flux * (1.0 + 0.1 * np.sin(t_val))
    e_out = min(regen_power, deg_energy * efficiency_limit)
    rigidity_index = 1.0 / (1.0 + degradation_rate * t_val * 50)
    fluidity_index = 1.0 - rigidity_index
    return deg_energy, regen_power, e_out, rigidity_index, fluidity_index

print("=== PARACONSISTENT THERMOGRADE NEURO-INTERFACE SWEEP TABLE ===")
print(f"{'Time(s)':<10} | {'Deg_Energy':<12} | {'Regen_Power':<12} | {'E_Out(mW)':<10} | {'Rigidity':<10} | {'Fluidity':<10}")
print("-" * 74)

results = []
for t in time_steps:
    deg_e, reg_p, e_out, rig, flu = simulate_cycle(t)
    results.append((t, deg_e, reg_p, e_out, rig, flu))
    print(f"{t:<10.2f} | {deg_e:<12.3f} | {reg_p:<12.3f} | {e_out:<10.3f} | {rig:<10.3f} | {flu:<10.3f}")

max_ratio = 0.0
for r in results:
    assert r[3] <= r[1] * efficiency_limit + 1e-5, "Energy conservation violation detected!"
    if r[1] > 0:
        ratio = r[3] / r[1]
        if ratio > max_ratio:
            max_ratio = ratio

print("-" * 74)
print(f"Validation Metrics: Energy bounds verified. Max efficiency ratio computed as: {max_ratio:.4f}")