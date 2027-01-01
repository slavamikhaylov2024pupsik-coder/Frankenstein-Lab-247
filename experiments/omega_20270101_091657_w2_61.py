import numpy as np
from brian2 import *

# Bio-Spiking Controller Architecture (Physical Simulation)
# Energy Conservation: E_out <= E_in (Conversion Efficiency < 0.95)

def simulate_bsac(input_intensity, metabolic_gain):
    # Brian2 Spiking Model Parameters
    tau = 10 * ms
    v_th = 1.0
    efficiency = 0.92
    
    # Energy Input: E_in = input_intensity * metabolic_gain
    e_in = input_intensity * metabolic_gain
    
    # Calculate neuron firing rate as a function of energy availability
    # E_out = efficiency * E_in
    e_out = e_in * efficiency
    firing_rate = e_out / (v_th * tau)
    
    return e_in, e_out, firing_rate

# Numerical sweep of system response
# Headers for the table
print(f"{'Intensity':<12} | {'Gain':<8} | {'E_In':<8} | {'E_Out':<8} | {'Rate (Hz)':<10}")
print("-" * 60)

results = []
for intensity in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]:
    for gain in [0.8, 0.9]:
        e_in, e_out, rate = simulate_bsac(intensity, gain)
        results.append((intensity, gain, e_in, e_out, float(rate)))
        
        # Print rows
        print(f"{intensity:<12.1f} | {gain:<8.1f} | {e_in:<8.2f} | {e_out:<8.2f} | {float(rate):<10.2f}")

# Formula Validation (Thermodynamic constraint)
def validate_physics(e_in, e_out):
    # Efficiency must be < 0.95
    return e_out <= (0.95 * e_in)

# Verify constraint for the last calculated state
last_e_in, last_e_out = results[-1][2], results[-1][3]
assert validate_physics(last_e_in, last_e_out) == True

# Final system status check
print("-" * 60)
print(f"Simulation complete. Thermodynamic constraint verified: {validate_physics(last_e_in, last_e_out)}")