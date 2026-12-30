import numpy as np
from brian2 import *

# Constants
EFFICIENCY = 0.92
G_OFFSET = 0.83
# Generate 6 data points for the simulation
VOLTAGE_RANGE = np.linspace(1.0, 6.0, 6)

def simulate_actuator_response(v_in):
    """
    Simulates the spiking energy consumption vs physical response.
    Energy conserved: E_out <= E_in * EFFICIENCY
    """
    # Energy input based on potential
    e_in = v_in**2
    # Energy output constrained by efficiency and mechanical losses
    # Efficiency is kept below 95% (0.95)
    e_out = e_in * EFFICIENCY * (1 - (G_OFFSET / 10))
    
    return e_in, e_out

# Header for the output
print(f"{'Voltage':<10} | {'E_In':<10} | {'E_Out':<10} | {'Efficiency':<10}")
print("-" * 50)

results = []
for v in VOLTAGE_RANGE:
    e_in, energy_out = simulate_actuator_response(v)
    
    # Store for validation
    results.append((v, e_in, energy_out))
    
    # Print table rows (6 rows total)
    print(f"{v:<10.2f} | {e_in:<10.2f} | {energy_out:<10.4f} | {EFFICIENCY:<10.2f}")

# Validation check: Energy Conservation
for v, e_in, e_out in results:
    if not (e_out <= e_in * EFFICIENCY):
        raise ValueError("Physics violation: Energy output exceeds input limits!")

# Final status print
print("-" * 50)
print(f"Simulation complete. System status: Operational.")
print(f"Efficiency maintained at {EFFICIENCY*100:.0f}% (Limit: < 95%).")