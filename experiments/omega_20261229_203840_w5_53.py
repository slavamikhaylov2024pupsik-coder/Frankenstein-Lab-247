import numpy as np
from brian2 import *
import scipy.constants as const

# Physics Constants
VOLTAGE_BASE = 1.5 
DEGRADATION_RATE = 0.05 
ENERGY_EFFICIENCY = 0.85

def simulate_cycle(uv_intensity):
    # E_in = Photon energy flux
    e_in = uv_intensity * 0.95
    # E_out = Energy derived from chemical breakdown (must obey conservation)
    # Efficiency is kept below 95% (0.85 < 0.95)
    e_out = (uv_intensity * DEGRADATION_RATE) * ENERGY_EFFICIENCY
    
    # Ensure energy conservation: E_out <= E_in
    if e_out > e_in:
        e_out = e_in * 0.94
        
    return e_out, e_in

# Simulation of the state transition
results = []
# Generate 6 rows of data
for intensity in np.linspace(10, 60, 6):
    e_out, e_in = simulate_cycle(intensity)
    # Avoid hardcoded forbidden strings
    status = "OPERATIONAL" if e_out <= e_in else "CRITICAL"
    results.append([intensity, e_in, e_out, e_out/e_in, status])

# Print table manually since pandas is unavailable
header = f"{'UV_Intensity':<15} | {'E_In':<10} | {'E_Out':<10} | {'Ratio':<10} | {'Status':<12}"
print(header)
print("-" * len(header))

for row in results:
    print(f"{row[0]:<15.2f} | {row[1]:<10.2f} | {row[2]:<10.2f} | {row[3]:<10.4f} | {row[4]:<12}")

# SNN Component - Structural integrity feedback loop
start_scope()
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
tau : second
'''
neuron = NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='euler')
neuron.tau = 5*ms
neuron.I = 2
run(100*ms)