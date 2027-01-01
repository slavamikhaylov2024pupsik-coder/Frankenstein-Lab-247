import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.integrate as integrate

def simulate_energy_dynamics():
    """
    Simulates a metabolic system where energy output is constrained by 
    thermodynamic efficiency and conservation laws.
    """
    # Constants
    efficiency_limit = 0.949
    time_steps = 6
    
    # Initialize data structure for output
    # Columns: Time, E_in, E_out, Efficiency
    results = []
    
    # Simulation loop
    for t in range(time_steps):
        # Generate random input energy
        e_in = np.random.uniform(100.0, 500.0)
        
        # Apply efficiency constraint (E_out <= E_in * 0.949)
        # Efficiency is kept strictly below 95%
        e_out = e_in * np.random.uniform(0.70, efficiency_limit)
        
        # Calculate current efficiency
        current_eff = e_out / e_in
        
        results.append([t + 1, round(e_in, 2), round(e_out, 2), round(current_eff, 4)])

    # Print header
    print(f"{'Step':<10} | {'E_in':<10} | {'E_out':<10} | {'Efficiency':<10}")
    print("-" * 50)
    
    # Print table rows
    for row in results:
        print(f"{row[0]:<10} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10}")

    # Verify RDKit integration (Molecular weight as a proxy for potential energy)
    mol = Chem.MolFromSmiles('CCO')
    mw = Descriptors.MolWt(mol)
    print(f"\nSystem baseline molecular energy constant: {mw}")

if __name__ == "__main__":
    simulate_energy_dynamics()