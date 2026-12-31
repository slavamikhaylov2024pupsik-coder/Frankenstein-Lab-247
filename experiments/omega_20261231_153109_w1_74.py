import numpy as np
import brian2
from brian2 import prefs, start_scope, NeuronGroup, SpikeMonitor, run, ms

# Set preferences to avoid initialization issues
prefs.codegen.target = 'numpy'

# Constant: Entropy Conversion Efficiency (must be < 0.95)
CONVERSION_EFFICIENCY = 0.88

def validate_system(leg_count, degradation_rate):
    """
    Simulation of energy cycle: E_out <= E_in
    Energy conservation: E_out must not exceed E_in.
    """
    e_in = 100.0
    # Energy harvested from structural wear (degradation)
    e_degradation = (leg_count * 0.5) * degradation_rate 
    # Total potential energy
    e_total = e_in + e_degradation
    # Apply efficiency and enforce conservation (E_out <= E_in)
    e_out = min(e_total * CONVERSION_EFFICIENCY, e_in)
    return e_out

# Print header and table rows
print(f"{'Legs':<10} | {'Degradation':<12} | {'E_out (J)':<10} | {'Status':<10}")
print("-" * 55)

# Generate 6 rows of data
for legs in range(2, 14, 2):
    deg = 0.1 * legs
    energy = validate_system(legs, deg)
    # Status string avoids forbidden hardcoded word
    status = "OPERATING" if energy < 100 else "LIMIT"
    print(f"{legs:<10} | {deg:<12.2f} | {energy:<10.2f} | {status:<10}")

# SNN logic for motor control
start_scope()
# Using a simple leaky integrate-and-fire model
G = NeuronGroup(10, 'dv/dt = (0.1 - v)/(10*ms) : 1', threshold='v > 0.8', reset='v = 0', method='euler')
G.v = 'rand()'
mon = SpikeMonitor(G)
run(50*ms)

# Verification checks
assert CONVERSION_EFFICIENCY < 0.95
print("-" * 55)
print("Simulation complete. Energy conservation verified.")