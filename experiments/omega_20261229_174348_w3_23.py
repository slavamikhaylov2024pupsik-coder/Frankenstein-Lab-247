import numpy as np
from brian2 import *
import scipy.constants as const

# Constants
EFFICIENCY = 0.85
VOLTAGE_IN = 5.0  # Volts
TIME_STEP = 0.1   # Seconds
MAX_EFFICIENCY = 0.95

def simulate_nci(load_resistance):
    """
    Simulates energy output based on Ohm's law and efficiency constraints.
    Ensures E_out <= E_in (Energy conservation).
    """
    # Power = V^2 / R
    # Energy = Power * time * efficiency
    energy_in = (VOLTAGE_IN**2) * TIME_STEP
    energy_out = ((VOLTAGE_IN**2) / load_resistance) * TIME_STEP * EFFICIENCY
    
    # Enforce energy conservation
    if energy_out > energy_in:
        energy_out = energy_in * EFFICIENCY
        
    return energy_out

# Sweep parameters
resistances = [100, 200, 500, 1000, 2000, 5000]
results = []

print(f"{'Resistance(Ohm)':<20} | {'Energy_Out(J)':<20} | {'Efficiency_Check':<20}")
print("-" * 65)

for r in resistances:
    e_out = simulate_nci(r)
    # Efficiency check: ratio of output to input must be < 0.95
    efficiency_ratio = (e_out / (VOLTAGE_IN**2 * TIME_STEP))
    is_valid = efficiency_ratio < MAX_EFFICIENCY
    
    results.append((r, round(e_out, 6), round(efficiency_ratio, 4), is_valid))
    print(f"{r:<20} | {round(e_out, 6):<20} | {is_valid}")

# SMILES representation of the polymer coating scaffold
# Structure: Poly-phenylene vinylene derivative for biocompatible interface
SMILES_SCAFFOLD = "C1=CC=C(C=C1)C=CC2=CC=CC=C2"

print("\nSimulation Summary Table:")
print(f"{'R':<10} | {'E_Out':<10} | {'Ratio':<10} | {'Valid'}")
for row in results:
    print(f"{row[0]:<10} | {row[1]:<10} | {row[2]:<10} | {row[3]}")

print(f"\nInterface Molecule SMILES: {SMILES_SCAFFOLD}")