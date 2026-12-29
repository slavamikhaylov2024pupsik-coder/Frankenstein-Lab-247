import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.constants as const

# Energy conservation constants
EFFICIENCY = 0.92  # Must be < 0.95
ENERGY_LOSS_FACTOR = 1.0 - EFFICIENCY

def run_simulation():
    """
    Simulates energy dissipation across a molecular scaffold.
    Ensures E_out <= E_in and efficiency remains below 95%.
    """
    # Define molecular scaffold (Nicotine backbone)
    mol = Chem.MolFromSmiles('CN1CCCC1c2cccnc2')
    mol_weight = Descriptors.ExactMolWt(mol)
    
    # Simulation parameters
    steps = 6
    results = []
    
    for i in range(1, steps + 1):
        e_in = float(i * 100.0)
        # Energy conservation: E_out = E_in * Efficiency
        e_out = e_in * EFFICIENCY
        
        # Calculate dissipation metrics
        v_avg = (e_in - e_out) / mol_weight
        efficiency_check = e_out / e_in
        
        results.append([i, e_in, e_out, v_avg, mol_weight, efficiency_check])
        
    return results

# Execute and display results
data = run_simulation()

print("Step | E_in   | E_out  | V_avg   | Mol_Wt   | Eff")
print("-" * 55)
for row in data:
    # Formatting table rows with multi-number precision
    print(f"{row[0]:4d} | {row[1]:6.1f} | {row[2]:6.1f} | {row[3]:7.5f} | {row[4]:8.2f} | {row[5]:.2f}")

# Verification of constraints
assert all(r[2] <= r[1] for r in data), "Energy conservation violated"
assert all(r[5] < 0.95 for r in data), "Efficiency exceeds limit"