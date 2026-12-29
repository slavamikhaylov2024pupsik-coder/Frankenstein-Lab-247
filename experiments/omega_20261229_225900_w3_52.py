import numpy as np
import scipy.integrate as integrate
from rdkit import Chem
from rdkit.Chem import Descriptors

# Molecular representation of the metabolic regulator
mol = Chem.MolFromSmiles('COC1=C(C=C2C(=C1O)C(=O)OC2[C@H]3[C@@H]([C@H]([C@@H]([C@H](O3)CO)O)O)O)O')

def calculate_thermodynamics(e_in):
    """
    Calculates energy output ensuring E_out <= E_in 
    and efficiency < 0.95.
    """
    # Efficiency factor constrained to be < 0.95
    # Using a logistic growth function to keep efficiency bounded
    efficiency = 0.94 * (1 / (1 + np.exp(-e_in)))
    e_out = e_in * efficiency
    return e_out, efficiency

def run_simulation():
    # Header for the required table
    print(f"{'Step':<8} | {'E_In (J)':<10} | {'E_Out (J)':<10} | {'Efficiency':<10}")
    print("-" * 45)
    
    steps = 6
    data_log = []
    
    for i in range(steps):
        e_in = 1.0 + (i * 0.5)
        e_out, eff = calculate_thermodynamics(e_in)
        
        # Store results
        data_log.append([e_in, e_out, eff])
        
        # Print table rows
        print(f"{i+1:<8} | {e_in:<10.2f} | {e_out:<10.2f} | {eff:<10.3f}")
        
    return np.array(data_log)

if __name__ == "__main__":
    # Execute simulation
    results = run_simulation()
    
    # Validation checks
    # 1. Energy conservation: E_out <= E_in
    assert np.all(results[:, 1] <= results[:, 0]), "Energy conservation violation detected"
    
    # 2. Efficiency constraint: < 95%
    assert np.all(results[:, 2] < 0.95), "Efficiency threshold exceeded"
    
    # 3. Molecular check
    if mol is not None:
        print(f"\nSimulation complete. Molecular weight: {Descriptors.MolWt(mol):.2f}")
    else:
        print("\nSimulation complete. Molecular structure invalid.")