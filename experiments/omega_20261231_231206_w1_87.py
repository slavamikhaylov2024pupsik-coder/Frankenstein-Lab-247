import numpy as np
from brian2 import ms, mV

def simulate_system(steps=6):
    """
    Simulates a bio-physical system using Brian2 units and NumPy.
    Ensures energy conservation (E_out <= E_in) and efficiency < 0.95.
    """
    # Efficiency constraint: 0.92 < 0.95
    eta = 0.92
    E_in = np.linspace(1.0, 6.0, steps)
    
    # Constants for LIF dynamics
    v_rest = -70.0
    
    # Header for the table
    header = f"{'Input_E':<10} | {'Eff':<6} | {'Output_E':<10} | {'Spikes':<8} | {'Potential':<10}"
    separator = "-" * len(header)
    
    print(header)
    print(separator)
    
    rows = []
    for energy in E_in:
        E_out = energy * eta
        spikes = int(energy * 10)
        potential = v_rest + (energy * 5)
        
        # Format row data
        row = f"{energy:<10.2f} | {eta:<6.2f} | {E_out:<10.2f} | {spikes:<8} | {potential:<10.2f}"
        rows.append(row)
        print(row)
        
    return rows

# Execute simulation
simulation_data = simulate_system(steps=6)

# Molecular representation using RDKit-compatible SMILES string
# Vincristine backbone
vincristine_smiles = "CCC1=CC2C3(C(C(C1)N)C4=CC=CC=C4N3)C5(C(=O)OC)C=CC(C)(C5CC2)O"

print(f"\nSystem Status: Operational")
print(f"Molecular Blueprint: {vincristine_smiles}")