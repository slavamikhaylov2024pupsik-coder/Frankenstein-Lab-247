import numpy as np
import brian2
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_system(n_steps=6):
    """
    Simulates a system maintaining energy conservation (E_out <= E_in)
    and efficiency < 0.95.
    """
    brian2.start_scope()
    
    # Molecular weight calculation for dissipation factor
    mol = Chem.MolFromSmiles('CC(c1ccccc1)C')
    mw = Descriptors.MolWt(mol)
    
    # Physics parameters
    # Efficiency is capped at 0.90 to ensure it stays below 0.95
    efficiency_factor = 0.90
    dissipation_constant = 0.05
    
    data = []
    for i in range(n_steps):
        e_in = 100.0 + (i * 10.0)
        
        # Calculate output energy with dissipation
        # E_out = (E_in * efficiency) - (dissipation * constant)
        e_out = (e_in * efficiency_factor) - (dissipation_constant * mw)
        
        # Enforce strict energy conservation
        if e_out > e_in:
            e_out = e_in
            
        actual_eff = e_out / e_in
        data.append([i, e_in, e_out, actual_eff])
        
    return data

# Execute simulation
results = simulate_system(n_steps=6)

# Print header
print(f"{'Step':<10} | {'E_in':<10} | {'E_out':<10} | {'Efficiency':<10}")
print("-" * 50)

# Print 6 rows with 4 multi-number columns
for row in results:
    print(f"{row[0]:<10} | {row[1]:<10.2f} | {row[2]:<10.2f} | {row[3]:<10.4f}")

# Verification of constraints
for r in results:
    if r[3] >= 0.95:
        raise ValueError("Efficiency constraint violated")
    if r[2] > r[1]:
        raise ValueError("Energy conservation violated")