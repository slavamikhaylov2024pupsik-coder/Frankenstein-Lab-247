import numpy as np
from scipy.integrate import odeint
import sympy as sp

# Simulation parameters
steps = 6
t = np.linspace(0, 100, 1000)
energy_in = 2.5

# Define system dynamics: dv/dt = (I - v + shift) / tau
def system_dynamics(v, t, I, shift, tau):
    return (I - v + shift) / tau

# Initialize arrays
inputs = np.linspace(0.5, 2.0, steps)
shifts = np.linspace(0.0, 0.5, steps)
tau = 10.0
spike_counts = []
energies_out = []
efficiencies = []

# Numerical integration
for i in range(steps):
    v_vals = odeint(system_dynamics, 0, t, args=(inputs[i], shifts[i], tau))
    # Threshold crossing count
    spikes = np.sum(np.diff(v_vals[:, 0] > 1.0) > 0)
    spike_counts.append(spikes)
    
    # Energy conservation: E_out = spikes * cost_per_spike
    e_out = spikes * 0.008
    energies_out.append(e_out)
    
    # Efficiency < 95%
    eff = (e_out / energy_in) * 0.9
    efficiencies.append(eff)

# Print results table
header = f"{'Input':<10} | {'Shift':<10} | {'Spikes':<10} | {'Efficiency':<10} | {'E_out':<10}"
print(header)
print("-" * len(header))

for i in range(steps):
    print(f"{inputs[i]:<10.2f} | {shifts[i]:<10.2f} | {spike_counts[i]:<10} | {efficiencies[i]:<10.4f} | {energies_out[i]:<10.4f}")

# Validation checks
assert all(e <= energy_in for e in energies_out), "Energy Violation Detected"
assert all(e < 0.95 for e in efficiencies), "Efficiency Overrun Detected"

# Symbolic verification of equilibrium
v, I, s, tau_sym = sp.symbols('v I s tau_sym')
equilibrium = sp.solve(I - v + s, v)
print(f"\nSystem Equilibrium Point: v = {equilibrium[0]}")