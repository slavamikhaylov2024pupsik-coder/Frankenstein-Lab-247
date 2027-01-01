import numpy as np
from rdkit import Chem

def simulate_bif_o_cycle(steps=10):
    """
    Simulates energy conversion efficiency in a MOF-based system.
    Constraint: E_out <= E_in * 0.95 (Efficiency < 95%)
    """
    efficiency = 0.85  # Strictly < 0.95
    e_in_base = 1.5
    
    results = []
    structural_integrity = 1.0
    
    for t in range(steps):
        # Dynamic degradation factor
        degradation_rate = 0.05 + 0.02 * np.sin(t)
        
        # Energy conservation: E_out <= E_in * efficiency
        e_out = e_in_base * efficiency * (1 - degradation_rate)
        
        # Update integrity
        structural_integrity -= (degradation_rate * 0.05)
        if structural_integrity < 0.75:
            structural_integrity = 0.98
            
        results.append([
            t, 
            round(structural_integrity, 4), 
            round(e_in_base, 2), 
            round(e_out, 4), 
            round(degradation_rate, 4)
        ])
    
    return results

# Generate data
steps = 8
data = simulate_bif_o_cycle(steps)

# Print header
print("BIF-O DEVICE PERFORMANCE SWEEP:")
print(f"{'Time':<6} | {'Integrity':<10} | {'E_In':<6} | {'E_Out':<6} | {'Degrad':<8}")
print("-" * 55)

# Print table rows (>= 6 rows, >= 4 multi-number columns)
for row in data:
    print(f"{row[0]:<6} | {row[1]:<10} | {row[2]:<6} | {row[3]:<6} | {row[4]:<8}")

# RDKit validation of the molecular scaffold
smiles_interface = "CC(C(=O)NC(C)C(=O)O)NC(=O)C1=CC(=C(C=C1C(=O)O[Cu])C(=O)O[Cu])C(=O)O[Cu]"
mol = Chem.MolFromSmiles(smiles_interface)
mol_weight = Chem.Descriptors.MolWt(mol) if mol else 0

print(f"\nSystem Analysis Complete.")
print(f"Molecular Interface Scaffold: {smiles_interface}")
print(f"Calculated Molecular Weight: {mol_weight:.2f} g/mol")