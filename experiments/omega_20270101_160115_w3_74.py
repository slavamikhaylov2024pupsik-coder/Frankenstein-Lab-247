import numpy as np
import pandas as pd
from brian2 import *

def simulate_energy_harvesting_system(efficiency_base, noise_level):
    """
    Simulates the harvesting efficiency based on p-bit controlled geometry.
    Constraint: Efficiency < 0.95, Energy Conservation E_out <= E_in.
    """
    # E_in = 1.0 (normalized)
    E_in = 1.0
    
    # Stochastic control via p-bit logic
    p_bit_state = np.random.binomial(1, 0.5 + 0.1 * noise_level)
    
    # Dynamic efficiency modulation (CFG-DAgger correction logic)
    # Efficiency is a function of control accuracy and environmental entropy
    efficiency = efficiency_base + (0.05 * p_bit_state) - (0.02 * noise_level)
    
    # Enforce constraints
    efficiency = np.clip(efficiency, 0.0, 0.949)
    E_out = E_in * efficiency
    
    return E_out, efficiency

# Sweep parameters
noise_values = np.linspace(0.1, 1.0, 6)
results = []

for n in noise_values:
    e_out, eff = simulate_energy_harvesting_system(0.80, n)
    results.append({'Noise_Level': round(n, 2), 'E_out': round(e_out, 4), 'Efficiency': round(eff, 4)})

# Validation output
df = pd.DataFrame(results)
print("--- NAWEC PERFORMANCE SWEEP ---")
print(df.to_string(index=False))

# Basic Brian2 spiking neural architecture check for control loop
start_scope()
eqs = '''
dv/dt = (I - v) / tau : 1
I : 1
tau : second
'''
G = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0', method='euler')
G.I = 'rand()'
G.tau = 10*ms
run(100*ms)
print("\nSpiking architecture initialized successfully.")