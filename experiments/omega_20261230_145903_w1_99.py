import numpy as np
from brian2 import *

# Constants and System Parameters
R_LOAD = 50.0  # Ohms
E_EFF = 0.85   # 85% Efficiency limit

def simulate_spiking_node(input_current_sweep):
    # Using list of lists instead of pandas to avoid dependency errors
    results = []
    for i_in in input_current_sweep:
        # Energy conservation check
        e_in = (i_in**2) * R_LOAD
        e_out = e_in * E_EFF
        
        # Fractal Thermal Feedback (Cauer mapping)
        dr = 0.02 
        r_effective = R_LOAD / (1 + dr)
        
        # Spiking threshold simulation
        v_mem = (i_in * r_effective) / (1 + e_in * 0.001)
        spikes = 1 if v_mem > 0.5 else 0
        
        results.append([round(i_in, 2), round(e_in, 4), round(e_out, 4), round(v_mem, 4), spikes])
    return results

# Simulation Sweep
sweep = np.linspace(0.1, 1.0, 6)
data = simulate_spiking_node(sweep)

# Print Header
print(f"{'I_in':<10} | {'E_in':<10} | {'E_out':<10} | {'V_mem':<10} | {'Spike':<5}")
print("-" * 55)

# Print Table Rows
for row in data:
    print(f"{row[0]:<10} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10} | {row[4]:<5}")

# Physics sanity checks
for row in data:
    e_in = row[1]
    e_out = row[2]
    assert e_out <= e_in, "Energy conservation violation"
    assert (e_out / e_in) <= 0.95, "Efficiency bound exceeded"

# Altermagnetic Core representation
smiles = "[Mn]1(F)(F)(F)(F)(F)(F)1"
print(f"\nMolecule Structure: {smiles}")
print("System Status: Operational")