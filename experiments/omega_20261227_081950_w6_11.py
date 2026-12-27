import numpy as np
from brian2 import *

# Reset Brian2 preferences
prefs.codegen.target = 'numpy'

# Simulation parameters
tau = 10*ms
a = 0.7
b = 0.8
epsilon = 0.08

# Simulation of "Forgetting" mechanism
def simulate_stability(slip_rate):
    # Efficiency kept below 95%
    return (1.0 - slip_rate) * 0.92

slip_rates = [0.05, 0.12, 0.18, 0.25, 0.35, 0.45]
results = []

for sr in slip_rates:
    eff = simulate_stability(sr)
    results.append((sr, round(1-sr, 2), round(eff, 3)))

# Print table using standard formatting instead of pandas
print(f"{'Slip_Rate':<12} | {'Retention':<12} | {'Efficiency':<12}")
print("-" * 42)
for row in results:
    print(f"{row[0]:<12} | {row[1]:<12} | {row[2]:<12}")

# SMILES representation
smiles = "O1C=CC2=C1C=CS2.C1=CC=C(C=C1)C=O" 
print(f"\nSubstrate SMILES: {smiles}")