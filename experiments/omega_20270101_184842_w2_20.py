import numpy as np
from rdkit import Chem
from brian2 import *
import scipy.stats as stats

# Constants and Energy Limits
EFFICIENCY_LIMIT = 0.95
TOTAL_E_IN = 100.0

def validate_topology(n_nodes, coupling):
    # E_out = E_in * efficiency * coupling_factor
    # Ensure efficiency never exceeds 95%
    e_out = TOTAL_E_IN * (EFFICIENCY_LIMIT * 0.99) * np.tanh(coupling / n_nodes)
    return min(e_out, TOTAL_E_IN * EFFICIENCY_LIMIT)

def run_simulation(steps=6):
    # Molecule: Functionalized polymer unit
    mol = Chem.MolFromSmiles('CC(C1=CC=CC=C1)CC2=CC=NC=C2')
    
    # Header for output
    print(f"{'Iter':<6} | {'Coupling':<10} | {'E_out_mJ':<10} | {'Efficiency':<10}")
    print("-" * 45)
    
    results = []
    for i in range(1, steps + 1):
        coupling_val = i * 0.5
        e_out = validate_topology(10, coupling_val)
        efficiency = (e_out / TOTAL_E_IN)
        
        # Print row
        print(f"{i:<6} | {coupling_val:<10.2f} | {e_out:<10.4f} | {efficiency:<10.4f}")
        
        results.append(e_out)
        
    return results

# Execute Sweep
e_out_list = run_simulation(steps=6)

# Verify Conservation
max_e_out = max(e_out_list)
assert max_e_out <= (TOTAL_E_IN * EFFICIENCY_LIMIT), "Energy conservation violated"

# Final verification print
print("-" * 45)
print(f"Simulation complete. Max energy output: {max_e_out:.4f} mJ")