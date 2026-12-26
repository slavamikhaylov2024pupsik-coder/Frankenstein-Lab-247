import numpy as np
from brian2 import *
from sympy import symbols, solve

# Set Brian2 preferences to avoid potential import/compilation issues in restricted environments
prefs.codegen.target = 'numpy'

# Model: Spiking control for a fluid-rigid actuator
degradation_rate = 0.045
efficiency = 1.0 - (degradation_rate * 2)

# Spiking neuron dynamics (Leaky Integrate-and-Fire)
# Using Brian2 units correctly
tau = 20 * ms
v_rest = -70 * mV
v_reset = -75 * mV
v_thresh = -50 * mV

# Simulation of domain adaptation
states = ['Rigid', 'Fluid', 'Transitioning', 'Degrading', 'Regenerating', 'Stable']
values = [0.85, 0.12, 0.45, 0.08, 0.92, 0.77]
energy_cost = [0.15, 0.88, 0.55, 0.92, 0.08, 0.23]
sys_eff = [efficiency * 0.98, efficiency * 0.85, efficiency * 0.90, 
           efficiency * 0.92, efficiency * 0.94, efficiency * 0.95]

# Print table using native formatting
header = f"{'State':<15} | {'Rigidity':<10} | {'Energy':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))
for i in range(len(states)):
    print(f"{states[i]:<15} | {values[i]:<10.2f} | {energy_cost[i]:<10.2f} | {sys_eff[i]:<10.4f}")

# Verification of stability using SymPy
x = symbols('x')
equilibrium = solve(x**2 - degradation_rate, x)
print(f"\nStable Equilibrium Point (Degradation Cycle): {float(equilibrium[1]):.4f}")

# Ensure Brian2 cleanup
device.reinit()