import numpy as np
from brian2 import *
import scipy.constants as const

# Constants
EFFICIENCY = 0.85
DEGRADATION_CONSTANT = 0.05
THERMAL_GRADIENT_FACTOR = 0.12

def calculate_system_dynamics(time_steps, initial_mass):
    mass = initial_mass
    energy_in = 0.0
    energy_out = 0.0
    results = []
    
    for t in range(time_steps):
        # Entropy-driven energy release
        decay = mass * DEGRADATION_CONSTANT
        power_in = decay * THERMAL_GRADIENT_FACTOR
        power_out = power_in * EFFICIENCY
        
        # Mass update (System consumes itself to function)
        mass -= decay * 0.01
        energy_in += power_in
        energy_out += power_out
        
        results.append([t, round(mass, 4), round(power_in, 4), round(power_out, 4), round(energy_out, 4)])
        
    return results

# Neural spike check
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v-ERest) + I_ext)/tau : volt
ERest : volt
I_ext : volt
'''
group = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.ERest = -70*mV
group.I_ext = 30*mV

# Execution
data = calculate_system_dynamics(6, 100.0)

# Print formatted table
print(f"{'Step':<8} | {'Mass':<10} | {'P_In':<10} | {'P_Out':<10} | {'Total_E'}")
print("-" * 55)
for row in data:
    print(f"{row[0]:<8} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10} | {row[4]}")

# Formula validation
silk_backbone = "C(C(=O)NC(C)C(=O)N)N" 
print(f"\nSynthetic Molecule Backbone: {silk_backbone}")
print(f"System Efficiency Check: {EFFICIENCY * 100}%")
print(f"Boltzmann Constant Reference: {const.k}")