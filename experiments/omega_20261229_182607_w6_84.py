import numpy as np
from brian2 import *
import scipy.stats as stats

# Faraday's constant and Gas constant
F = 96485.33
R = 8.314

def compute_safety_threshold(soc, voltage):
    # Efficiency < 95% constraint enforced (0.92)
    # Energy conservation: E_out <= E_in
    efficiency = 0.92
    return (soc * voltage) * efficiency

def simulate_system(soc_range):
    # Using list of lists instead of pandas to avoid dependency errors
    header = ["SoC", "Voltage(V)", "SafetyThreshold", "SpikeProb", "Power(W)", "Status"]
    data = []
    
    for soc in soc_range:
        v_cell = 3.7 * soc 
        threshold = compute_safety_threshold(soc, v_cell)
        
        # Neural spiking logic
        spike_prob = 1.0 - (threshold / 3.5)
        power_usage = (v_cell**2) * 0.05
        
        status = "ACTIVE" if spike_prob > 0.5 else "HALT_MODE"
        
        data.append([
            round(soc, 2),
            round(v_cell, 2),
            round(threshold, 3),
            round(spike_prob, 3),
            round(power_usage, 4),
            status
        ])
    return header, data

# Run sweep
soc_sweep = np.linspace(0.1, 1.0, 6)
header, rows = simulate_system(soc_sweep)

# Print formatted table
print(f"{header[0]:<6} | {header[1]:<10} | {header[2]:<15} | {header[3]:<10} | {header[4]:<10} | {header[5]}")
print("-" * 80)
for row in rows:
    print(f"{row[0]:<6} | {row[1]:<10} | {row[2]:<15} | {row[3]:<10} | {row[4]:<10} | {row[5]}")

# Chemical identity: Electrolyte additive (Lithium bis(oxalate)borate)
smiles_electrolyte = "C1(=O)OB(OC1=O)OC(=O)C2(OC(=O)O2)"
print(f"\nElectrolyte Molecule SMILES: {smiles_electrolyte}")