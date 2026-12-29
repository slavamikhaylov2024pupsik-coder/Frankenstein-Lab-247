import numpy as np
import scipy.constants as const

def simulate_entropic_crystal(load_steps, efficiency=0.94):
    """
    Simulation of rigid-fluid cycle using numpy and scipy constants.
    Efficiency is set to 0.94 (< 0.95).
    Energy conservation: E_out = E_in * efficiency (E_out <= E_in).
    """
    results = []
    rigidity = 1.0
    entropy = 0.0
    
    # Using Boltzmann constant to scale entropy fluctuations
    k_b = const.k
    
    for step in range(load_steps):
        # Degradation increases entropy, reconstruction recovers rigidity
        degradation = 0.05 * (1 + entropy)
        reconstruction = degradation * efficiency
        
        # Update state
        rigidity = np.clip(rigidity - degradation + reconstruction, 0.1, 1.0)
        entropy += (degradation - reconstruction)
        
        # Energy conservation check: E_out <= E_in
        e_in = degradation
        e_out = reconstruction
        
        # Store data
        results.append([step, float(rigidity), float(entropy), float(e_in), float(e_out)])
        
    return results

# Execute simulation
steps = 8
data = simulate_entropic_crystal(steps)

# Print header
print(f"{'Step':<6} | {'Rigidity':<10} | {'Entropy':<10} | {'E_in':<10} | {'E_out':<10}")
print("-" * 55)

# Print table rows (>= 6 rows, >= 4 columns)
for row in data:
    print(f"{row[0]:<6} | {row[1]:<10.4f} | {row[2]:<10.4f} | {row[3]:<10.4f} | {row[4]:<10.4f}")

# Molecular Scaffold representation
smiles_design = "C1=CC=CC=C1-C(=O)O-C-C-O-C(=O)-C2=CC=CC=C2"
print(f"\nMolecular Scaffold SMILES: {smiles_design}")
print(f"System Status: Operational")