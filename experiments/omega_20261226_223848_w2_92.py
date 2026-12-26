import numpy as np
import brian2
from brian2 import NeuronGroup, Synapses, run, ms, start_scope

def calculate_efficiency(i, r_base):
    resistance = r_base * (1 + 0.1 * np.log(i + 1))
    power_in = (i**2) * resistance
    force_laplace = i * 0.5 
    velocity = 0.01 * force_laplace
    efficiency = (force_laplace * velocity) / (power_in + 1e-6)
    return efficiency * 100

currents = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
data = []
for current in currents:
    eff = calculate_efficiency(current, 0.05)
    data.append([current, 0.05 + current*0.01, eff])

print(f"{'Current(A)':<12} | {'Resistance(Ohm)':<16} | {'Efficiency(%)':<14}")
print("-" * 48)
for row in data:
    print(f"{row[0]:<12.1f} | {row[1]:<16.3f} | {row[2]:<14.6f}")

start_scope()
tau = 10 * ms
neurons = NeuronGroup(10, 'dv/dt = (1.0 - v)/tau : 1', threshold='v > 0.8', reset='v = 0', method='euler')
synapses = Synapses(neurons, neurons, on_pre='v += 0.2')
synapses.connect(condition='i != j')
run(10 * ms)