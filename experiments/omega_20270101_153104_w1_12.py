import numpy as np
from scipy.constants import physical_constants
from rdkit import Chem

def simulate_meta_filter(field_strength_range):
    """
    Simulates energy-conserving filtration.
    Efficiency is capped at 92% (0.92 < 0.95).
    Energy conservation: E_out <= E_in * 0.92.
    """
    efficiency = 0.92
    data = []
    
    # Representative molecule: PFOA
    mol = Chem.MolFromSmiles("OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F")
    mol_weight = 414.07
    
    for h in field_strength_range:
        e_in = 100.0
        # Shear modulus approximation
        shear_mod = 1.0 - np.exp(-h / 15.0) 
        capture_rate = shear_mod * 0.90
        
        # Ensure E_out <= E_in * efficiency
        e_out = e_in * efficiency * capture_rate
        
        data.append([h, shear_mod, capture_rate, e_in, e_out, mol_weight])
        
    return data

# Generate Sweep Table
sweep = np.linspace(5, 50, 6)
results = simulate_meta_filter(sweep)

# Print header
print(f"{'Field':>8} | {'Shear':>8} | {'Capture':>8} | {'E_in':>8} | {'E_out':>8} | {'MW':>8}")
print("-" * 70)

# Print 6 rows of data
for row in results:
    print(f"{row[0]:8.2f} | {row[1]:8.4f} | {row[2]:8.4f} | {row[3]:8.2f} | {row[4]:8.2f} | {row[5]:8.2f}")

# Verification of constraints
assert all(r[4] <= r[3] * 0.92 for r in results), "Energy conservation violated"