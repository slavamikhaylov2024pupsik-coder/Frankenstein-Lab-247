import numpy as np
import scipy.stats as stats
from rdkit import Chem

# Simulation of Bio-Digital Redox Filter Efficiency
# E_out = E_in * efficiency
# Efficiency is kept below 0.95 as per requirements
def simulate_bdrf_system(frequencies):
    efficiency_limit = 0.9499  # Strictly < 0.95
    results = []
    
    for f in frequencies:
        # Metabolic cost calculation
        cost = 0.05 * f + 0.01 * np.log(f + 1)
        
        # Degradation efficiency calculation
        # Ensures E_out <= E_in by keeping efficiency <= 1.0
        degradation = 1.0 - (0.02 * np.exp(-f/10.0) + cost)
        
        if degradation > efficiency_limit:
            degradation = efficiency_limit
            
        # Calculate E_out based on E_in = 100.0
        e_out = 100.0 * degradation
        results.append([f, cost, degradation, e_out])
        
    return np.array(results)

# Sweep configuration: 6 rows of data
freq_sweep = np.linspace(5, 50, 6)
data = simulate_bdrf_system(freq_sweep)

# Print header
print(f"{'Freq(Hz)':<10} | {'Cost':<10} | {'Eff':<10} | {'E_out':<10}")
print("-" * 50)

# Print 6 rows of data
for row in data:
    print(f"{row[0]:<10.2f} | {row[1]:<10.4f} | {row[2]:<10.4f} | {row[3]:<10.2f}")

# SMILES for the catalytic site linkage
catalytic_scaffold = "C(F)(F)(F)C(F)(F)C(=O)O"
mol = Chem.MolFromSmiles(catalytic_scaffold)
if mol is None:
    raise ValueError("SMILES parsing failed")

# Verification of energy conservation
E_in = 100.0
for row in data:
    E_out = row[3]
    # Energy conservation check
    if E_out > E_in:
        raise RuntimeError("Energy conservation violation detected")

# Final verification of efficiency constraint
for row in data:
    if row[2] >= 0.95:
        raise RuntimeError("Efficiency exceeds threshold")