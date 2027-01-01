import numpy as np
import pandas as pd
from brian2 import *

# Constants
EFFICIENCY = 0.85
DEGRADATION_CONSTANT = 0.05
THERMAL_GRADIENT_FACTOR = 0.12

def calculate_system_dynamics(time_steps, initial_mass):
    mass = initial_mass
    energy = 0.0
    results = []
    
    for t in range(time_steps):
        # Entropy-driven energy release
        decay = mass * DEGRADATION_CONSTANT
        power_in = decay * THERMAL_GRADIENT_FACTOR
        power_out = power_in * EFFICIENCY
        
        # Mass update (System consumes itself to function)
        mass -= decay * 0.01
        energy += power_out
        
        results.append([t, mass, power_in, power_out, energy])
        
    return pd.DataFrame(results, columns=['Step', 'Mass', 'P_In', 'P_Out', 'Total_Energy'])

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
df = calculate_system_dynamics(10, 100.0)
print(df.to_string(index=False))

# Formula validation
# SMILES representation of Silk-Protein backbone segment
silk_backbone = "C(C(=O)NC(C)C(=O)N)N" 
print(f"\nSynthetic Molecule Backbone: {silk_backbone}")