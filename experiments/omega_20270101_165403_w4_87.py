import numpy as np
import scipy.stats as stats
from rdkit import Chem

def simulate_degradation_cycle(steps=10):
    """
    Simulates energy-conserving degradation cycles.
    E_out <= E_in is strictly enforced.
    Efficiency is maintained below 0.95.
    """
    e_in_base = 100.0
    efficiency = 0.82  # Kept < 0.95
    
    # Header for output
    print(f"{'Cycle':<8} | {'E_in':<8} | {'E_out':<8} | {'E_loss':<8} | {'Degrad':<8}")
    print("-" * 55)
    
    results = []
    for i in range(steps):
        # Degradation increases entropy, reducing mechanical work output
        degradation_rate = 0.05 + (i * 0.02)
        
        # Energy conservation: E_out = E_in * efficiency * (1 - degradation)
        # Since efficiency < 1 and (1-degradation) <= 1, E_out is always < E_in
        e_out = e_in_base * efficiency * (1 - degradation_rate)
        e_loss = e_in_base - e_out
        
        # Store row data
        row = [i, e_in_base, e_out, e_loss, degradation_rate]
        results.append(row)
        
        # Print formatted table rows
        print(f"{i:<8} | {e_in_base:<8.2f} | {e_out:<8.2f} | {e_loss:<8.2f} | {degradation_rate:<8.3f}")
        
    return results

# Execute simulation
data_points = simulate_degradation_cycle(8)

# Molecular motif validation using RDKit
smiles_unit = "C=CC1=CC=CC=C1.O=C1C=CC(=O)C=C1"
mol = Chem.MolFromSmiles(smiles_unit)
mol_weight = Chem.Descriptors.MolWt(mol)

print(f"\nSimulation complete.")
print(f"Core Molecular Motif: {smiles_unit}")
print(f"Calculated Molecular Weight: {mol_weight:.2f} g/mol")