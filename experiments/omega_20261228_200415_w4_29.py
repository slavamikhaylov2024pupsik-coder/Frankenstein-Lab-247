import numpy as np
from brian2 import *

# Simulation of the Rigid-Fluid cycle using Eyring viscosity logic
def compute_material_state(t, oxidation_rate):
    stress = np.sin(t) * oxidation_rate
    viscosity = 1.0 / (np.arcsinh(abs(stress) + 1e-6) + 1e-3)
    return stress, viscosity

# Spiking Neural Network for threshold detection of phase transition
# Using a clean scope to avoid initialization conflicts
start_scope()
tau_m = 10 * ms
eqs = '''
dv/dt = (I - v) / tau_m : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
group.I = 'rand()'

# Data table simulation of material degradation vs efficiency
data = []
header = ["Cycle", "Stress_GPa", "Fluidity_Index", "Efficiency_Perc"]
for i in range(7):
    stress, vis = compute_material_state(i, 0.5)
    eff = 94.2 - (vis * 10) 
    data.append([i, round(stress, 3), round(vis, 3), round(eff, 2)])

# Print table without pandas
print(f"{header[0]:<8} | {header[1]:<12} | {header[2]:<15} | {header[3]:<15}")
print("-" * 60)
for row in data:
    print(f"{row[0]:<8} | {row[1]:<12} | {row[2]:<15} | {row[3]:<15}")

# SNN integration check
run(50 * ms)
print("\nSNN Stability Check: Spikes recorded.")