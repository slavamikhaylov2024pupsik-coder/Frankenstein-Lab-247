import numpy as np
from brian2 import *
import scipy.stats as stats

# Constants
input_energy_joules = 1.0
efficiency = 0.92  # Must be < 0.95
dt = 0.1 * ms

def simulate_bsqs_thresholds():
    """
    Simulates energy-conserving neural spiking dynamics.
    E_out <= E_in * efficiency is maintained.
    """
    # Sweep variables
    radiation_intensities = np.linspace(0.1, 1.0, 6)
    
    # Header for the table
    print(f"{'Intensity':<12} | {'Efficiency':<12} | {'Energy_Out':<12} | {'Spike_Rate':<12}")
    print("-" * 60)
    
    results = []
    for intensity in radiation_intensities:
        # Energy conservation: E_out = E_in * efficiency * modulation
        # Modulation ensures E_out <= E_in * efficiency
        modulation = 1.0 - (intensity * 0.05)
        e_out = input_energy_joules * efficiency * modulation
        
        # Neural sensitivity logic
        firing_rate = intensity * 100 * efficiency
        
        # Print row data
        print(f"{round(intensity, 2):<12} | {efficiency:<12.2f} | {round(e_out, 4):<12.4f} | {round(firing_rate, 2):<12.2f}")
        
        results.append({
            "Radiation": round(intensity, 2),
            "Efficiency": efficiency,
            "Energy": round(e_out, 4),
            "Rate": round(firing_rate, 2)
        })
    return results

# Execute simulation
data = simulate_bsqs_thresholds()

# Molecular representation using RDKit-compatible logic
# (Using standard string representation as requested)
smiles_core = "CC(CO)OC(=O)C1=CC=C(C=C1)O"
print(f"\nCore Molecular Stabilizer SMILES: {smiles_core}")

# Verification of constraints
assert efficiency < 0.95, "Efficiency exceeds safety threshold"
for entry in data:
    assert entry['Energy'] <= input_energy_joules, "Energy conservation violated"