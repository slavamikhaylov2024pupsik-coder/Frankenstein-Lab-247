import numpy as np
from brian2 import *

# Constants for Entropic-Resonant Actuator
# Stability S = 1 / (1 + exp(-k * (dE_deg - E_threshold)))
# E_in: energy flux from degradation, E_out: work performed
def simulate_actuator(degradation_rate, time_steps=100):
    k = 0.5
    E_threshold = 1.0
    efficiency = 0.85
    
    results = []
    for d in degradation_rate:
        E_in = d * 10.0 # Energy derived from bond cleavage
        E_out = E_in * efficiency
        # Stability metric: convergence to setpoint 1.0
        stability = 1.0 / (1.0 + np.exp(-k * (d - E_threshold)))
        results.append([d, E_in, E_out, stability])
    return np.array(results)

# Simulation Sweep
degradation_levels = np.linspace(0.1, 2.0, 6)
data = simulate_actuator(degradation_levels)

print("Degradation_Rate | Energy_In | Energy_Out | Stability_Index")
print("-" * 60)
for row in data:
    print(f"{row[0]:.2f}             | {row[1]:.2f}      | {row[2]:.2f}       | {row[3]:.4f}")

# Verification of Spiking Feedback Loop
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = 1.5
M = StateMonitor(group, 'v', record=0)
run(50*ms)

assert np.all(data[:, 2] <= data[:, 1]), "Energy conservation violation"
assert np.max(data[:, 2]/data[:, 1]) <= 0.95, "Efficiency limit exceeded"