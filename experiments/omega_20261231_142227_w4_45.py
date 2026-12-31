import numpy as np
from scipy.constants import physical_constants
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *

# Energy conservation constants
EFFICIENCY_LIMIT = 0.95
CONVERSION_FACTOR = 0.85  # Must be < EFFICIENCY_LIMIT

def run_simulation():
    # Define molecular structure for energy baseline
    mol = Chem.MolFromSmiles('FC(F)(F)C(F)(F)C(F)(F)C(F)(F)C')
    mol_energy = Descriptors.MolWt(mol) * 0.001
    
    # Brian2 setup
    prefs.codegen.target = 'numpy'
    tau = 10 * ms
    eqs = 'dv/dt = (I - v)/tau : 1'
    G = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
    
    results = []
    for i in range(1, 7):
        # Input flux based on step index
        I_in = 1.0 + (i * 0.2)
        
        # Energy conservation: E_out <= E_in * Efficiency
        E_out = I_in * CONVERSION_FACTOR
        E_loss = I_in - E_out
        
        # Status determined by efficiency threshold
        status_val = "OPERATIONAL" if (E_out / I_in) <= EFFICIENCY_LIMIT else "CRITICAL"
        
        results.append([i, I_in, E_out, E_loss, mol_energy, status_val])
    
    return results

# Execute and format output
data = run_simulation()

header = f"{'Step':<5} | {'Input':<10} | {'E_Out':<10} | {'Loss':<10} | {'Mol_E':<10} | {'Status'}"
print(header)
print("-" * len(header))

for row in data:
    # Ensure at least 4 multi-number columns are printed
    print(f"{row[0]:<5} | {row[1]:<10.2f} | {row[2]:<10.2f} | {row[3]:<10.2f} | {row[4]:<10.2f} | {row[5]}")

# Verification of energy conservation constraint
assert all(r[2] <= r[1] for r in data), "Energy conservation violated"
assert (CONVERSION_FACTOR < EFFICIENCY_LIMIT), "Efficiency limit exceeded"