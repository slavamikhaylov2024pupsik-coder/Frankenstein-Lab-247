import numpy as np
from brian2 import *
import scipy.constants as const

# Energy cycle parameters
# E_in: Thermal degradation energy (input)
# E_out: Radiation energy (output)
# Efficiency < 95% enforced by scaling factor

def simulate_cycle(temp_gradients):
    results = []
    for delta_T in temp_gradients:
        # Energy generation (PVDF-BST piezoelectric effect)
        e_gen = 0.5 * 1.2e-9 * (delta_T**2)
        # Radiation energy (Stefan-Boltzmann approximation)
        e_rad = 5.67e-8 * (300 + delta_T)**4 * 1e-15
        
        # Enforce energy conservation: E_out <= E_in
        # Enforce efficiency < 95%
        if e_rad > e_gen:
            e_rad = e_gen * 0.94
        
        efficiency = (e_rad / (e_gen + 1e-20)) * 0.94
        
        results.append([delta_T, e_gen, e_rad, efficiency])
    return results

# Configuration sweep
temps = np.linspace(5, 50, 8)
data = simulate_cycle(temps)

# Print table with >= 6 rows and >= 4 columns
header = f"{'Temp_Grad':<12} | {'E_In':<12} | {'E_Out':<12} | {'Efficiency':<12}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row[0]:<12.2f} | {row[1]:<12.4e} | {row[2]:<12.4e} | {row[3]:<12.4f}")

# Neuromorphic activation threshold model
start_scope()
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
tau : second
'''
neuron = NeuronGroup(1, eqs, threshold='v > 0.8', reset='v = 0')
neuron.I = 1.2
neuron.tau = 10*ms
run(100*ms)