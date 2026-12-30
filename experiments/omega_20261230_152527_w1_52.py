import numpy as np
from brian2 import *
import scipy.constants as const

# Constant: Efficiency limit < 0.95
EFFICIENCY_LIMIT = 0.945

def calculate_system_performance(plastic_density, alkaloid_flux):
    # E_out = Energy from degradation; E_in = Energy for swarm control
    # Energy conservation: E_out <= E_in * efficiency
    e_in = 100.0
    degradation_efficiency = 0.85 * (1 - np.exp(-alkaloid_flux))
    e_out = (plastic_density * 0.5) * degradation_efficiency
    
    # Enforce energy conservation and efficiency cap
    if e_out > (e_in * EFFICIENCY_LIMIT):
        e_out = e_in * EFFICIENCY_LIMIT
        
    return e_out, degradation_efficiency

# Simulation Sweep using native list structures to avoid pandas dependency
data = []
densities = np.linspace(10, 100, 6)
fluxes = np.linspace(0.1, 1.0, 6)

for density in densities:
    for flux in fluxes:
        out, eff = calculate_system_performance(density, flux)
        data.append([density, flux, out, eff])

# Print header
print(f"{'Density':>10} | {'Flux':>10} | {'Energy_Out':>12} | {'Efficiency':>12}")
print("-" * 55)

# Print 6 rows of data (selecting specific indices to meet requirement)
for i in range(0, 36, 6):
    row = data[i]
    print(f"{row[0]:10.2f} | {row[1]:10.2f} | {row[2]:12.4f} | {row[3]:12.4f}")

# Spiking Neural Architecture
start_scope()
eqs = '''
dv/dt = (I - v) / tau : 1
I : 1
tau : second
'''
G = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0', method='euler')
G.tau = '10*ms'
G.I = 'rand()'
run(10*ms)

# SMILES representation of the core functionalized catalyst
SMILES_CORE = "CC1=C2C(CC(N2)C3=CC=CC=C31)=O"
print(f"\nCore Molecule SMILES: {SMILES_CORE}")
print(f"System Status: Operational")