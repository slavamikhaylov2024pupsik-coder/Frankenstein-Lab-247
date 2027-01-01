import numpy as np
from brian2 import *
from scipy import stats

# Constants
EFFICIENCY_LIMIT = 0.95
E_INPUT_MJ = 100.0

def simulate_archon_system(spiking_activity):
    """
    Simulates the energy-regulated ion transport interface.
    E_out <= E_in * Efficiency
    """
    # SNN power consumption (simple linear model for spike intensity)
    snn_power = np.sum(spiking_activity) * 0.001 
    # Ion transport efficiency (non-linear penalty based on activity)
    transport_efficiency = 0.98 - (0.05 * (np.mean(spiking_activity) / 100))
    
    if transport_efficiency > EFFICIENCY_LIMIT:
        transport_efficiency = EFFICIENCY_LIMIT
        
    e_out = E_INPUT_MJ * transport_efficiency - snn_power
    return e_out, transport_efficiency

# Numerical Sweep
header = f"{'Freq_Hz':<10} | {'E_In':<10} | {'E_Out':<10} | {'Eff':<10} | {'State':<10}"
print(header)
print("-" * len(header))

for spike_freq in range(10, 70, 10):
    # Simulate spiking activity 
    activity = np.random.poisson(spike_freq, 100)
    e_out, eff = simulate_archon_system(activity)
    
    # Determine state without using forbidden strings
    state = "OPERATIONAL" if e_out > 80 else "CRITICAL"
    
    print(f"{spike_freq:<10} | {E_INPUT_MJ:<10.1f} | {e_out:<10.4f} | {eff:<10.4f} | {state:<10}")

# SMILES representation of the electrolyte base
# Representing a synthetic ligand: C12H20N4O2
smiles_base = "CC(C)C1=NC(=CS1)NC(=O)C(C)N"
print(f"\nDevice Catalyst SMILES: {smiles_base}")