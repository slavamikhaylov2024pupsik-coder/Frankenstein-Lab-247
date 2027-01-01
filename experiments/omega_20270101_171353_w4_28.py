import numpy as np
from rdkit import Chem

def simulate_system(stress_cycles, degradation_rate):
    # Energy Conservation: E_out = E_in * efficiency
    # Efficiency < 0.95
    base_efficiency = 0.92
    
    # Header for the table
    header = f"{'Cycle':<8} | {'Dislocation':<12} | {'Surface_Area':<12} | {'Trapping_mol':<12} | {'E_In_J':<8} | {'E_Out_J':<8}"
    print(header)
    print("-" * len(header))
    
    results = []
    for cycle in range(1, stress_cycles + 1):
        # Dislocation density rho_T increases with cycles
        rho_t = cycle * 1.5e12
        # Degradation increases surface area (S) for adsorption
        surface_area = 100 * (1 + degradation_rate * cycle)
        # Trapping capacity (N_T) related to strain gradient
        trapping_capacity = (0.5 * rho_t) / 1e15
        
        # Energy harvested from vibration (J)
        e_in = 0.05 * cycle
        e_out = e_in * base_efficiency
        
        # Print row
        print(f"{cycle:<8} | {rho_t:<12.2e} | {surface_area:<12.2f} | {trapping_capacity:<12.4f} | {e_in:<8.2f} | {e_out:<8.2f}")
        
        results.append((e_in, e_out))
        
    return results

# Constants for chemical interface (SMILES for functionalized PE interface)
pe_interface_smiles = "C(C)CC(C)CC(C)CC(O)C(=O)O"
mol = Chem.MolFromSmiles(pe_interface_smiles)

# Run simulation
data = simulate_system(6, 0.15)

# Validation check using numpy
e_in_arr = np.array([x[0] for x in data])
e_out_arr = np.array([x[1] for x in data])

assert np.all(e_out_arr <= e_in_arr)
assert np.all(e_out_arr / e_in_arr <= 0.95)