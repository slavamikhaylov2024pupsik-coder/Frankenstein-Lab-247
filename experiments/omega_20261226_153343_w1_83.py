import numpy as np
from brian2 import *

# Simulation of actuator stiffness via degradation (Entropy-Driven)
def simulate_actuator_cycle(degradation_rate):
    t = np.linspace(0, 10, 100)
    # Stiffness (E) increases as material degrades
    stiffness = 100 + (degradation_rate * 50 * t)
    # Efficiency is lower than 95% due to heat dissipation
    efficiency = 0.94 - (0.01 * degradation_rate)
    return stiffness, efficiency

# Define degradation rates
rates = [0.1, 0.5, 1.2, 2.5, 4.0, 5.0]
results = [simulate_actuator_cycle(r) for r in rates]

# Print formatted table using standard library
header = f"{'Degradation':<15} | {'Mean_Stiffness':<15} | {'Loss_Pct':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))

for i, r in enumerate(rates):
    stiff, eff = results[i]
    loss = round((1 - eff) * 100, 2)
    print(f"{r:<15} | {stiff.mean():<15.2f} | {loss:<10.2f} | {eff:<10.4f}")

# SNN Logic snippet for control
# Using explicit scope management to avoid import-related namespace collisions
try:
    start_scope()
    eqs = '''
    dv/dt = (I - v) / (10*ms) : 1
    I : 1
    '''
    neurons = NeuronGroup(2, eqs, threshold='v>1', reset='v=0', method='euler')
    neurons.I = [0.5, 1.2]
    run(10*ms)
except Exception as e:
    print(f"SNN Simulation skipped: {e}")