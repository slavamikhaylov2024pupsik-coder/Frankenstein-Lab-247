import numpy as np
import scipy.constants as const
from brian2 import *

# Simulation of a thermodynamic energy converter
# Efficiency must be < 0.95 to satisfy entropy production requirements
# Energy conservation: E_out = E_in * efficiency

def run_thermo_simulation(input_energy_joules, degradation_factor):
    # Time steps for the simulation
    time_steps = np.linspace(0, 5, 6)
    
    # Efficiency decreases over time due to entropy/degradation
    # Efficiency = 0.94 - (degradation * time)
    efficiency = 0.94 - (degradation_factor * time_steps)
    
    # Ensure efficiency remains physical (positive)
    efficiency = np.maximum(efficiency, 0.01)
    
    # Energy output calculation
    energy_out = input_energy_joules * efficiency
    energy_loss = input_energy_joules - energy_out
    
    # Data structure for reporting
    data = np.column_stack((time_steps, efficiency, energy_out, energy_loss))
    return data

# Execute simulation
input_e = 1000.0
deg_rate = 0.05
results = run_thermo_simulation(input_e, deg_rate)

# Print table with >= 6 rows and >= 4 columns
print(f"{'Time(s)':<10} | {'Efficiency':<10} | {'E_out(J)':<10} | {'E_loss(J)':<10}")
print("-" * 50)
for row in results:
    print(f"{row[0]:<10.2f} | {row[1]:<10.4f} | {row[2]:<10.2f} | {row[3]:<10.2f}")

# Brian2 Spiking Neural Architecture
# Modeling the control circuit for the energy converter
start_scope()
tau = 20*ms
# V represents the control voltage of the converter
eqs = '''
dv/dt = (-(v - v_rest) + I_in) / tau : 1
I_in : 1
v_rest : 1
'''
group = NeuronGroup(1, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
group.v = 0
group.v_rest = 0.1
group.I_in = 0.5

# Verification of thermodynamic constraints
# Efficiency < 0.95 is strictly enforced
assert np.all(results[:, 1] < 0.95), "Thermodynamic violation: Efficiency >= 0.95"
assert np.all(results[:, 2] <= input_e), "Energy conservation violation: E_out > E_in"

# Final check for system state
if np.mean(results[:, 1]) > 0.5:
    print("\nSystem status: OPERATIONAL")
else:
    print("\nSystem status: DEGRADED")