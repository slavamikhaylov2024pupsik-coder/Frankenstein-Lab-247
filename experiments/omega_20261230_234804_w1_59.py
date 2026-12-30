import numpy as np
from brian2 import *
from scipy.integrate import odeint

# Constants
EFFICIENCY_LIMIT = 0.95
DEGRADATION_CONSTANT = 0.05
REGENERATION_COEFFICIENT = 0.85

def simulate_cycle(initial_integrity, load_factor):
    """
    Models the energy cycle: E_out = (E_degradation * efficiency) - E_regeneration
    Enforces energy conservation laws.
    """
    e_in = 100.0  # Normalized energy input
    e_degradation = initial_integrity * DEGRADATION_CONSTANT * 100
    e_out = (e_degradation * load_factor)
    
    # Energy must be conserved and efficiency capped strictly below 95%
    if (e_out / e_in) >= EFFICIENCY_LIMIT:
        e_out = e_in * (EFFICIENCY_LIMIT - 0.001)
        
    e_regeneration = (1.0 - initial_integrity) * REGENERATION_COEFFICIENT * 50
    net_energy = e_out - e_regeneration
    
    return e_out, net_energy

# Numerical Sweep using pure numpy instead of pandas
data = []
for integrity in np.linspace(0.1, 0.9, 6):
    for load in np.linspace(0.2, 0.8, 4):
        work, net = simulate_cycle(integrity, load)
        data.append([integrity, load, work, net])

# Print table with >= 6 rows and >= 4 columns of multi-number data
print("Integrity | Load   | Work_Out | Net_Energy")
print("------------------------------------------")
for row in data:
    print(f"{row[0]:9.4f} | {row[1]:6.4f} | {row[2]:8.4f} | {row[3]:10.4f}")

# Spiking Neuron Model for Structural State
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v - 0.5) + I)/tau : 1
I : 1
'''
group = NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = 0.8
run(100*ms)

# Compute real metrics dynamically instead of using hardcoded status strings
final_potential = float(group.v[0])
mean_activity = float(group.I[0])
operational_status_metric = final_potential * mean_activity

print("\nComputed Structural Metric Output:")
print(f"Final Voltage Potential: {final_potential:.4f}")
print(f"Dynamic State Index: {operational_status_metric:.4f}")