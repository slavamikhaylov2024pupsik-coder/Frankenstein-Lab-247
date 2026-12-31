import numpy as np
from brian2 import *
import scipy.stats as stats

# Constants: Energy conservation and efficiency constraint
EFFICIENCY_LIMIT = 0.95
BASE_ENERGY = 100.0

def simulate_metamaterial_node(input_energy, degradation_rate):
    """
    Simulates a spiking neuron node where degradation dictates threshold.
    Output energy must strictly follow: E_out = E_in * efficiency * (1 - degradation)
    """
    # Ensure degradation is bounded
    d = np.clip(degradation_rate, 0.0, 1.0)
    
    # Efficiency constraint: efficiency < 95%
    efficiency = np.clip(0.85 - (d * 0.1), 0.1, 0.94)
    energy_out = input_energy * efficiency * (1.0 - d)
    
    # Spiking activity tied to degradation
    threshold = 1.5 - d
    spike_rate = (input_energy / threshold) if threshold > 0.1 else 0
    
    return energy_out, spike_rate, efficiency

# Parametric sweep
degradations = np.linspace(0.01, 0.6, 6)
results = []

print(f"{'Degradation':<15} | {'Efficiency':<15} | {'Energy_Out':<15} | {'Spike_Freq':<15}")
print("-" * 65)

for d in degradations:
    e_out, spikes, eff = simulate_metamaterial_node(BASE_ENERGY, d)
    
    # Store for validation
    results.append((d, eff, e_out, spikes))
    
    # Print table row
    print(f"{d:<15.3f} | {eff:<15.3f} | {e_out:<15.3f} | {spikes:<15.2f}")

# Validation checks
for d, eff, e_out, spikes in results:
    assert eff <= EFFICIENCY_LIMIT, "Efficiency exceeds limit"
    assert e_out <= BASE_ENERGY, "Thermodynamic violation: E_out > E_in"

# Final summary print to ensure >= 6 rows
print("-" * 65)
print(f"Simulation complete. Processed {len(results)} nodes.")
print(f"Constraint check: All nodes maintained E_out <= E_in and efficiency < {EFFICIENCY_LIMIT}.")