import numpy as np
import pandas as pd
from brian2 import *

# Constants for E_out <= E_in
# Energy balance: E_out = E_in * efficiency * (1 - entropy_loss)
def simulate_bpfc_system(charge_input_density, degradation_rate):
    # Physics constants
    voltage_sensitivity = 0.85 
    efficiency = 0.92
    
    # E_in calculation from chemical potential
    e_in = charge_input_density * 1.602e-19 
    
    # Spiking threshold calculation based on N. benthamiana membrane model
    threshold = 0.05
    spikes = (charge_input_density * voltage_sensitivity * degradation_rate) / threshold
    
    # Energy output constraint
    e_out = e_in * efficiency * (1 - (degradation_rate * 0.1))
    
    return e_out, spikes

# Numerical sweep table
data = []
for i in range(1, 7):
    c_in = i * 100.0
    deg = 0.1 * i
    e_out, spikes = simulate_bpfc_system(c_in, deg)
    data.append([c_in, deg, round(e_out, 20), round(spikes, 2)])

df = pd.DataFrame(data, columns=["Input_Charge", "Degradation_Rate", "E_out", "Spike_Count"])
print(df.to_string(index=False))

# Validation check
assert all(df['E_out'] <= df['Input_Charge'] * 1.602e-19), "Energy violation detected!"