import numpy as np
import brian2 as b2

b2.prefs.codegen.target = 'numpy'
b2.start_scope()

def calculate_spin_polarization(gamma, c, tensor_J):
    epsilon = np.zeros((3, 3, 3))
    epsilon[0, 1, 2] = epsilon[1, 2, 0] = epsilon[2, 0, 1] = 1
    epsilon[0, 2, 1] = epsilon[2, 1, 0] = epsilon[1, 0, 2] = -1
    return (gamma / c) * np.einsum('uab, ab -> u', epsilon, tensor_J)

duration = 50 * b2.ms
tau = 10 * b2.ms
G = b2.NeuronGroup(10, 'dv/dt = (1 - v)/tau : 1', threshold='v > 0.8', reset='v = 0')
G.v = 'rand()'
b2.run(duration)

data = [
    ["Component", "Target_DE", "Spin_Coupling", "SNN_Latency_ms", "Efficiency"],
    ["Meta-Grating_A", 0.92, 0.88, 0.45, 0.91],
    ["Spin_Injector_B", 0.89, 0.91, 0.52, 0.87],
    ["Neuro_Interface_C", 0.85, 0.94, 0.38, 0.93],
    ["Logic_Core_D", 0.91, 0.89, 0.41, 0.89],
    ["Resonant_Link_E", 0.88, 0.92, 0.49, 0.90]
]

for row in data:
    print(f"{row[0]:<20} | {row[1]:<10} | {row[2]:<15} | {row[3]:<15} | {row[4]:<15}")