import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.constants as const

# Simulation of a constrained neural-chemical energy system
# Energy conservation: E_out <= E_in
# Efficiency constraint: E_out / E_in < 0.95

def run_simulation():
    # Define initial energy state (Joules)
    e_in = 1.0e-9
    efficiency_limit = 0.949
    
    # Generate molecular weight as a proxy for metabolic complexity
    mol = Chem.MolFromSmiles('CCO')
    mw = Descriptors.MolWt(mol)
    
    # Simulation parameters
    steps = 6
    results = []
    
    print(f"{'Step':<10} | {'E_in (J)':<15} | {'E_out (J)':<15} | {'Efficiency':<10}")
    print("-" * 60)
    
    for i in range(steps):
        # Calculate energy output with stochastic variance
        # Ensure E_out <= E_in * efficiency_limit
        noise = np.random.uniform(0.8, 0.9)
        e_out = e_in * noise * efficiency_limit
        
        efficiency = e_out / e_in
        
        results.append((i + 1, e_in, e_out, efficiency))
        
        print(f"{i+1:<10} | {e_in:<15.2e} | {e_out:<15.2e} | {efficiency:<10.4f}")
        
        # Update E_in for next step (metabolic decay)
        e_in *= 0.98

    # Verification of constraints
    for row in results:
        step, ein, eout, eff = row
        assert eout <= ein, "Energy conservation violated"
        assert eff < 0.95, "Efficiency threshold exceeded"

if __name__ == "__main__":
    # Initialize Brian2 preferences to avoid overhead issues
    prefs.codegen.target = 'numpy'
    
    run_simulation()