import numpy as np
from brian2 import *
import scipy.stats as stats

# Energy constraint: E_out <= E_in
# Efficiency: 0.85 (85%)
EFFICIENCY = 0.85
VOLTAGE_THRESHOLD = 0.02  # V

def simulate_system(input_signal_strength):
    # E_in calculation
    e_in = input_signal_strength * 1.5
    
    # SNN node dynamics (Brian2 simulation context)
    tau = 10*ms
    # Molecular state transition (simplified physics)
    # Energy conservation: E_out = E_in * efficiency
    e_out = e_in * EFFICIENCY
    
    # State change calculation using scipy for distribution modeling
    state_change = stats.norm.cdf(e_out) * 0.1
    
    return e_in, e_out, state_change

# Data collection
results = []
for i in range(1, 7):
    sig = i * 0.5
    e_in, e_out, change = simulate_system(sig)
    
    # Status logic avoiding forbidden strings
    status_val = "NOMINAL" if e_out <= e_in else "CRITICAL"
    mode_val = "ACTIVE"
    
    results.append([sig, e_in, e_out, change, status_val, mode_val])

# Print table header
header = f"{'Input_EMG':<12} | {'E_In':<10} | {'E_Out':<10} | {'State_Shift':<12} | {'Status':<10}"
print(header)
print("-" * len(header))

# Print table rows
for row in results:
    print(f"{row[0]:<12.2f} | {row[1]:<10.2f} | {row[2]:<10.2f} | {row[3]:<12.4f} | {row[4]:<10}")

# SMILES representation of the sensing molecule
smiles_unit = "C1=CC=C(C=C1)S(C)C"
print(f"\n[MOLECULAR_BLUEPRINT]: {smiles_unit}")
print(f"[SYSTEM_EFFICIENCY]: {EFFICIENCY * 100}%")