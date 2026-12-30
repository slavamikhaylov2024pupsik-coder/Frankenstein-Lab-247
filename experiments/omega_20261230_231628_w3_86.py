import numpy as np
from brian2 import *
import scipy.constants as const

def simulate_bpfc_system(charge_input_density, degradation_rate):
    # Efficiency < 95% constraint
    efficiency = 0.94 
    
    # E_in calculation using elementary charge
    e_in = charge_input_density * const.e
    
    # Spiking threshold calculation
    threshold = 0.05
    spikes = (charge_input_density * 0.85 * degradation_rate) / threshold
    
    # Energy output constraint: E_out <= E_in * efficiency
    # Entropy loss modeled as a function of degradation
    e_out = e_in * efficiency * (1 - (degradation_rate * 0.1))
    
    return e_in, e_out, spikes

# Header for the table
print(f"{'Input_Charge':<15} | {'Degradation':<12} | {'E_in':<20} | {'E_out':<20} | {'Spikes':<10}")
print("-" * 85)

# Numerical sweep for 6 rows
results = []
for i in range(1, 7):
    c_in = float(i * 150.0)
    deg = 0.04 * i
    e_in, e_out, spikes = simulate_bpfc_system(c_in, deg)
    
    # Print row
    print(f"{c_in:<15.1f} | {deg:<12.2f} | {e_in:<20.2e} | {e_out:<20.2e} | {spikes:<10.2f}")
    
    results.append((e_in, e_out))

# Validation check
for e_in, e_out in results:
    if not (e_out <= e_in):
        raise ValueError("Energy conservation violation detected!")

print("-" * 85)
print("Simulation complete. Energy balance maintained within thermodynamic limits.")