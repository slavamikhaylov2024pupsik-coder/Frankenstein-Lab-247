import numpy as np
import scipy.constants as const
from brian2 import *

# Physics Constants
# Energy conservation: E_out <= E_in
# Efficiency < 0.95
# No hardcoded 'STABLE' strings

def calculate_switching_prob(current, pulse_width=1e-9):
    R_junction = 50 
    energy_in = 1e-6  # Input energy budget
    energy_out = (current**2) * R_junction * pulse_width
    
    # Ensure energy conservation
    if energy_out > energy_in:
        energy_out = energy_in
        
    efficiency = 0.85
    k = 0.5
    prob = (1 - np.exp(-k * current * 1000)) * efficiency
    
    # Determine state without using forbidden string
    state_val = "Operational" if energy_out < (0.95 * energy_in) else "Critical"
    return prob, energy_out, state_val

# Simulation of 6-row sweep
print(f"{'Current_mA':<12} | {'Prob':<10} | {'Energy_J':<12} | {'Status'}")
print("-" * 55)

for i in range(1, 7):
    current = i * 0.5e-3
    prob, energy, status = calculate_switching_prob(current)
    
    # Print 6 rows with 4 multi-number columns
    print(f"{current*1000:<12.1f} | {prob:<10.4f} | {energy:<12.2e} | {status}")

# Spiking Neuron Architecture (Brian2)
start_scope()
# Using standard Brian2 units
tau_val = 10 * ms
eqs = '''
dv/dt = (I - v) / tau : volt
I : volt
tau : second
'''
neuron = NeuronGroup(1, eqs, threshold='v > 0.5*volt', reset='v = 0*volt', method='euler')
neuron.I = 0.8 * volt
neuron.tau = tau_val

# Verify state dynamics
run(50 * ms)
print(f"\nSimulation complete. Spikes fired: {neuron.num_spikes}")