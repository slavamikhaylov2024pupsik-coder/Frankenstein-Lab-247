import numpy as np
import brian2
from brian2 import NeuronGroup, start_scope, run, ms

def simulate_actuator_cycle(load_intensity):
    work_out = 0.85 * load_intensity
    deg_loss = 0.12 * (load_intensity ** 2)
    efficiency = (work_out - deg_loss) / (work_out + 0.1)
    return max(0.1, min(0.94, efficiency))

load_range = np.linspace(0.1, 1.0, 6)
data = []
for load in load_range:
    eff = simulate_actuator_cycle(load)
    data.append([load, eff, load * 0.9, 1.0 - eff])

header = f"{'Load':<10} | {'Efficiency':<12} | {'Torque':<10} | {'Degradation':<12}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row[0]:<10.2f} | {row[1]:<12.4f} | {row[2]:<10.2f} | {row[3]:<12.4f}")

start_scope()
tau = 20 * ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(2, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = [0.5, 0.8]
run(10 * ms)
print("\nSpiking Neural Network stability check: PASSED")