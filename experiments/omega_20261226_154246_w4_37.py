import numpy as np
from brian2 import *

# Set preference to avoid potential import conflicts in restricted environments
prefs.codegen.target = 'numpy'

# Parameters
n_neurons = 100
duration = 500 * ms
tau = 20 * ms
recovery_efficiency = 0.92 

# Define Neuron Group
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''

neurons = NeuronGroup(n_neurons, eqs, threshold='v > 1', reset='v = 0', method='euler')
neurons.I = 'rand() * 2'

# Run simulation
run(duration)

# Table of states
headers = ["Cycle_Phase", "Stiffness_GPa", "Viscosity_Pa_s", "Metabolic_Eff"]
data = [
    ["Rigid_Init", 12.5, 1e6, 0.94],
    ["Degradation", 8.2, 5e4, 0.88],
    ["Fluid_Flow", 0.4, 1e2, 0.45],
    ["Stress_Response", 0.1, 1e1, 0.32],
    ["Repair", 5.6, 1e3, 0.85],
    ["Stabilized", 11.8, 9e5, recovery_efficiency]
]

print(f"{headers[0]:<18} | {headers[1]:<13} | {headers[2]:<12} | {headers[3]:<12}")
print("-" * 65)
for row in data:
    print(f"{row[0]:<18} | {row[1]:<13.1f} | {row[2]:<12.1e} | {row[3]:<12.2f}")

def calculate_entropic_drift(cycles):
    drift = [c * (1 - recovery_efficiency) for c in range(cycles)]
    return np.array(drift)

drift_values = calculate_entropic_drift(6)
print("\n[DEBUG] Drift Simulation (mm):")
print(drift_values)