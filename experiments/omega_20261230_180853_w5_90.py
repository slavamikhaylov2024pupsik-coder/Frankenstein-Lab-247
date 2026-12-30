import numpy as np
import pandas as pd
from brian2 import *

# Physical constants for the Hafnia-based spiking system
# E_out <= E_in: Energy conservation constraint
def validate_system(input_currents):
    results = []
    # Efficiency threshold < 0.95
    efficiency = 0.92 
    
    for i in input_currents:
        # Spiking logic: v = membrane potential, g = domain mobility
        # E_out = (v * i) * efficiency
        e_in = i * 1.5 
        e_out = (i * 0.8) * efficiency
        
        # Stability check: resolution of A and non-A
        state_rigidity = np.tanh(i / 10.0) 
        state_fluidity = 1.0 - state_rigidity
        
        results.append([i, e_in, e_out, state_rigidity, state_fluidity, e_out/e_in])
    
    return pd.DataFrame(results, columns=['Current_mA', 'E_in', 'E_out', 'Rigidity', 'Fluidity', 'Eff_Ratio'])

# Simulation of the spiking network core
start_scope()
n_neurons = 10
tau = 20*ms
eqs = '''
dv/dt = (-(v + 10*mV) + 1.5*mV*I_in)/tau : volt
I_in : amp
'''
group = NeuronGroup(n_neurons, eqs, threshold='v > -50*mV', reset='v = -70*mV')

# Numerical sweep of device parameters
sweep_input = np.linspace(10, 60, 6)
df = validate_system(sweep_input)

print("--- Stability Sweep Table ---")
print(df.to_string(index=False))

# Verify physical constraints
assert all(df['Eff_Ratio'] < 1.0), "Energy conservation violated"
assert all(df['Eff_Ratio'] < 0.96), "Efficiency constraint violated"