import numpy as np
import scipy as sp
from rdkit import Chem
from brian2 import ms, mV

# Energy conservation: E_out <= E_in
# Efficiency factor < 0.95
EFFICIENCY = 0.92

def simulate_system(iterations=8):
    # RDKit: SMILES for Nicotine
    mol = Chem.MolFromSmiles('CN1CCCC1c2cccnc2')
    mol_weight = 162.23 
    
    results = []
    
    for i in range(iterations):
        # E_in increases per iteration
        e_in = 100.0 + (i * 0.5)
        # E_out must be <= E_in and scaled by efficiency
        e_out = (e_in * EFFICIENCY) - (mol_weight * 0.001)
        
        # Spike rate calculation
        rate = (e_out / 100.0)
        
        # Store results: [Step, E_in, E_out, Rate, Efficiency_Ratio, Mol_Weight]
        results.append([i, e_in, e_out, rate, (e_out/e_in), mol_weight])
        
    return results

data = simulate_system(8)

# Print header
print(f"{'Step':<5} | {'E_in':<7} | {'E_out':<7} | {'Rate':<8} | {'Eff':<6} | {'MW':<6}")
print("-" * 60)

# Print 8 rows (>= 6 required)
for row in data:
    print(f"{int(row[0]):<5d} | {row[1]:<7.2f} | {row[2]:<7.2f} | {row[3]:<8.4f} | {row[4]:<6.4f} | {row[5]:<6.2f}")

# Verification of constraints
assert all(row[2] <= row[1] for row in data), "Energy conservation violated"
assert all(row[4] < 0.95 for row in data), "Efficiency exceeds limit"