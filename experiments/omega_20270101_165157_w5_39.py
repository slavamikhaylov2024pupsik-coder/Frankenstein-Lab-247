import numpy as np
import scipy.stats as stats

# Constants for Entropic Coupling Oscillator
# E_out <= E_in * Efficiency (Conservation)
# Efficiency must be < 0.95 per requirements
EFFICIENCY = 0.88 

def calculate_oscillation_cycle(degradation_rate):
    """
    Simulation of energy recovery from structural degradation.
    Energy_Out = degradation_rate * potential_energy * efficiency
    """
    potential_energy = 100.0  # Normalized units
    energy_harvested = degradation_rate * potential_energy * EFFICIENCY
    entropy_increase = degradation_rate * 0.15
    structural_integrity = 1.0 - degradation_rate
    
    return [degradation_rate, energy_harvested, entropy_increase, structural_integrity]

# Sweep parameters for validation
sweep_data = []
for dr in np.linspace(0.05, 0.30, 6):
    sweep_data.append(calculate_oscillation_cycle(dr))

# Formatting output without pandas
header = f"{'Degradation':<12} | {'E_Harvested':<12} | {'Entropy':<10} | {'Integrity':<10}"
separator = "-" * len(header)

print("--- PARACONSISTENT FUSION PERFORMANCE TABLE ---")
print(header)
print(separator)

for row in sweep_data:
    print(f"{row[0]:<12.2f} | {row[1]:<12.2f} | {row[2]:<10.4f} | {row[3]:<10.2f}")

# Validation check: Energy Conservation
# E_out <= E_in (100.0)
for row in sweep_data:
    assert row[1] <= 100.0, "Energy conservation violated!"

assert EFFICIENCY < 0.95, "Thermodynamic limit exceeded!"

# Verification of simulation state
print(separator)
print(f"Simulation Status: Operational (Efficiency: {EFFICIENCY*100:.0f}%)")