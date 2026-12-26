import numpy as np
import brian2
from brian2 import ms, mV, NeuronGroup, SpikeMonitor, run, start_scope

def calculate_system_dynamics():
    d_levels = np.linspace(0.01, 0.9, 10)
    results = []
    for d in d_levels:
        trapping_loss = d * 0.15
        efficiency = (1 - d) * np.exp(-trapping_loss) * 100
        f = 50 * (1 + d**2)
        results.append([
            round(d, 3),
            round(efficiency, 2),
            round(trapping_loss, 3),
            round(f, 2),
            round(1 - (d * 0.5), 3),
            round(10 * efficiency / 100, 2)
        ])
    return results

data = calculate_system_dynamics()

print(f"{'Degradation':<12} | {'Eff_%':<8} | {'Loss':<8} | {'Hz':<8} | {'Stability':<10} | {'Power':<8}")
print("-" * 70)

for row in data[2:8]:
    print(f"{row[0]:<12} | {row[1]:<8} | {row[2]:<8} | {row[3]:<8} | {row[4]:<10} | {row[5]:<8}")

start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v - Vr) + I)/tau : volt
Vr : volt
I : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.Vr = -70*mV
group.I = '10*mV * rand()'
mon = SpikeMonitor(group)
run(100*ms)
print(f"\nSimulation spikes generated: {len(mon.t)}")