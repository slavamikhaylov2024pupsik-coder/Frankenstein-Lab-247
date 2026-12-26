import numpy as np
import brian2
from brian2 import NeuronGroup, SpikeMonitor, run, start_scope, ms, mV

def simulate_haptic_node(stress_levels, phase_shifts):
    results = []
    for s, p in zip(stress_levels, phase_shifts):
        efficiency = 1.0 - (0.05 * np.log1p(s) + 0.02 * (p**2))
        results.append([
            s, 
            p, 
            1.2 + (0.1 * s), 
            40.0 + (5.0 * p), 
            round(efficiency, 4), 
            "Stable" if efficiency > 0.85 else "Transient"
        ])
    return results

stress = np.linspace(10, 50, 6)
phases = np.linspace(0, 5, 6)
data = simulate_haptic_node(stress, phases)

print(f"{'Stress_MPa':<12} | {'Pol_Deg':<8} | {'Latency':<8} | {'Rate_Hz':<8} | {'Fidelity':<8} | {'Stability'}")
print("-" * 75)
for row in data:
    print(f"{row[0]:<12.2f} | {row[1]:<8.2f} | {row[2]:<8.2f} | {row[3]:<8.2f} | {row[4]:<8.4f} | {row[5]}")

start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v - v_rest) + I)/tau : volt
v_rest : volt
I : volt
'''
group = NeuronGroup(6, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.v = -70*mV
group.v_rest = -70*mV
group.I = [0.1 + (0.01 * s) for s in stress]*mV
M = SpikeMonitor(group)
run(100*ms)