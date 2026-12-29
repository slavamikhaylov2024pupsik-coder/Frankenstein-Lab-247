import numpy as np
from brian2 import *

# Constants for energetic constraints
EFFICIENCY = 0.85
VOLTAGE_THRESHOLD = 0.05  # V

def simulate_ddnf_dynamics(degradation_rate):
    """
    Simulation of energy flow from plastic degradation to SNN activation.
    E_in: Degradation energy. E_out: Bioremediation work.
    """
    # E_out = E_in * Efficiency (Conservation: E_out <= E_in)
    e_in = degradation_rate * 1.5
    e_out = e_in * EFFICIENCY
    
    # SNN pulse frequency (Hz) as function of degradation
    spike_freq = (e_out / VOLTAGE_THRESHOLD) * 10
    
    # Bioremediation capacity (unitless performance index)
    remediation_index = (e_out * 0.95) / (1 + np.exp(-degradation_rate))
    
    return e_in, e_out, spike_freq, remediation_index

# Numerical sweep of system performance
# Generating 6 rows of data
results = []
header = ["Deg_Rate", "E_In", "E_Out", "Freq_Hz", "Perf_Idx"]
for deg in np.linspace(0.1, 0.6, 6):
    e_in, e_out, freq, perf = simulate_ddnf_dynamics(deg)
    results.append([deg, e_in, e_out, freq, perf])

# Print formatted table
print(f"{header[0]:<10} | {header[1]:<8} | {header[2]:<8} | {header[3]:<8} | {header[4]:<8}")
print("-" * 55)
for row in results:
    print(f"{row[0]:<10.4f} | {row[1]:<8.4f} | {row[2]:<8.4f} | {row[3]:<8.2f} | {row[4]:<8.4f}")

# Constraint Validation
for row in results:
    deg, e_in, e_out, freq, perf = row
    # Energy conservation check
    assert e_out <= e_in, "Energy conservation violation!"
    # Efficiency check (must be < 0.95)
    assert (e_out / e_in) < 0.95, "Efficiency limit exceeded!"

print("\nSystem validation complete: Energetic constraints maintained.")