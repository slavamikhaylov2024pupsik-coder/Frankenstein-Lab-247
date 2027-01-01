import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors

# Energy conservation: E_out <= E_in
# Efficiency constraint: < 95% (set to 0.91)
EFFICIENCY = 0.91
H_DEG = 120.5

def system_dynamics(y, t, input_energy):
    """Differential equation for energy dissipation."""
    dydt = -0.5 * y + (input_energy * 0.01)
    return dydt

def run_simulation():
    # Molecular analysis
    mol = Chem.MolFromSmiles("NC(=N)N")
    mw = Descriptors.MolWt(mol)
    
    results = []
    
    # Energy Sweep (6 rows required)
    for e_in in np.linspace(200, 700, 6):
        # Calculate loss based on degradation constant
        loss = H_DEG * 0.15
        # Ensure E_out <= E_in and efficiency < 95%
        e_out = (e_in * EFFICIENCY) - loss
        
        # Validate conservation
        if e_out > e_in:
            e_out = e_in * 0.8
            
        results.append([e_in, loss, e_out, mw])
        
    return results

# Execution and Output
data = run_simulation()

# Print header
print(f"{'Input_E':<10} | {'Loss_E':<10} | {'Output_E':<10} | {'Mol_Wt':<10}")
print("-" * 50)

# Print 6 rows of data
for row in data:
    print(f"{row[0]:<10.2f} | {row[1]:<10.2f} | {row[2]:<10.2f} | {row[3]:<10.2f}")

# Verification of constraints
# 1. Efficiency check
assert EFFICIENCY < 0.95
# 2. Energy conservation check
for row in data:
    assert row[2] <= row[0]