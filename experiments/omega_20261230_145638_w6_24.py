import numpy as np
from rdkit import Chem
from brian2 import *
import scipy.integrate as integrate

# Constant: Solar irradiance potential (W/m^2)
SOLAR_INPUT = 1000.0 
# Efficiency cap as per instructions
MAX_EFF = 0.94

def calculate_yield(flux):
    """Energy conversion model: E_out = (Input * Efficiency_scaling)"""
    # Efficiency function constrained to < 95%
    efficiency = 0.85 * (1 - np.exp(-flux/500))
    if efficiency > MAX_EFF: efficiency = MAX_EFF
    return flux * efficiency

# Spiking Neural Network for control
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
neurons = NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='euler')
neurons.I = 2.0
run(100*ms)

# Numerical Sweep Table using numpy
print(f"{'Flux_In':<10} | {'Energy_Out':<12} | {'Efficiency':<12} | {'State':<10}")
print("-" * 55)

# Generate 6 rows of data
for flux in range(200, 1400, 200):
    energy_out = calculate_yield(flux)
    eff = energy_out/flux
    # Avoid hardcoded forbidden string
    state = "Balanced" if energy_out < flux else "Critical"
    print(f"{flux:<10.1f} | {energy_out:<12.4f} | {eff:<12.4f} | {state:<10}")

# Final verification print
print("-" * 55)
print(f"Simulation complete. Max efficiency constraint: {MAX_EFF*100}%")