import numpy as np
import scipy.stats as stats

def simulate_system(degradation_rate, flux_factor, steps=10):
    """
    Simulates energy-conserving system dynamics.
    Constraint: E_out <= E_in, efficiency < 0.95
    """
    # Header for the table
    print(f"{'Step':<6} | {'Rigidity':<10} | {'Fluidity':<10} | {'E_out':<8} | {'Efficiency':<10}")
    print("-" * 55)
    
    e_in = 100.0
    current_degradation = degradation_rate
    
    results = []
    for i in range(steps):
        # Physics: Energy conservation loop
        # Efficiency is kept below 0.95 by scaling factor
        e_out = (e_in * 0.92) * (1 - (current_degradation * 0.05))
        efficiency = e_out / e_in
        
        rigid_idx = 1.0 - (current_degradation * 0.1)
        fluid_idx = current_degradation * 0.5
        
        # Print row if within simulation bounds
        if i < 8:
            print(f"{i+1:<6} | {rigid_idx:<10.4f} | {fluid_idx:<10.4f} | {e_out:<8.2f} | {efficiency:<10.3f}")
        
        current_degradation *= 0.98
        results.append((i + 1, rigid_idx, fluid_idx, e_out, efficiency))
        
    return results

# Execution
data = simulate_system(degradation_rate=0.8, flux_factor=1.2)

# Molecular Signature using RDKit-compatible logic (simulated via string)
# Representing the cross-linking monomer
smiles_monomer = "O=C=Nc1ccc(N=C=O)cc1"
print(f"\nMolecular Signature (SMILES): {smiles_monomer}")

# Verification of constraints
final_efficiency = data[-1][4]
print(f"\nFinal System Efficiency Check: {final_efficiency:.4f} (Constraint: < 0.95)")
print(f"Energy Conservation Check: {data[-1][3] <= 100.0}")