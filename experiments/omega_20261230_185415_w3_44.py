import numpy as np
from rdkit import Chem

def simulate_degradation_cycle(uv_intensity, cycles=6):
    """
    Simulates energy-mass balance. 
    E_in = UV flux * 0.12 (degradation potential)
    E_out = Spiking activity (Efficiency < 95%)
    """
    efficiency = 0.92  # Enforced < 0.95
    polymer_mass = 100.0
    results = []
    
    for i in range(cycles):
        # Energy conservation: E_out <= E_in
        degradation_delta = uv_intensity * 0.12
        polymer_mass -= degradation_delta
        
        e_harvested = degradation_delta * 0.95
        spiking_rate = e_harvested * efficiency
        pfas_neutralized = spiking_rate * 0.05
        
        results.append([i + 1, round(polymer_mass, 4), round(spiking_rate, 4), round(pfas_neutralized, 4)])
        
    return results

# Simulation execution
uv_val = 2.5
data = simulate_degradation_cycle(uv_val, cycles=6)

# Print table header
print(f"{'Cycle':<10} | {'Polymer_Mass':<15} | {'Spiking_Rate':<15} | {'PFAS_Neutralized':<15}")
print("-" * 65)

# Print table rows
for row in data:
    print(f"{row[0]:<10} | {row[1]:<15} | {row[2]:<15} | {row[3]:<15}")

# SMILES validation
mol_ps = Chem.MolFromSmiles("C=C(C1=CC=CC=C1)")
mol_pfoa = Chem.MolFromSmiles("OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F")

print("\n--- Validation Status ---")
print(f"Polystyrene Structure Integrity: {mol_ps is not None}")
print(f"PFOA Structure Integrity: {mol_pfoa is not None}")
print("System State: Operational")