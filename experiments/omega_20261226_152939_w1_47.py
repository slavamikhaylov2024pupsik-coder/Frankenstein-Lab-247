import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

# SMILES for key agents
monomer = "CC(=C)C(=O)NC(C)C"  # NIPAM
pollutant = "FC(F)(F)C(F)(F)C(F)(F)C(=O)O"  # PFCA

def simulate_cycle(steps=6):
    # Using numpy arrays instead of pandas for data structure
    headers = ["Cycle_ID", "Load_mg", "Degradation", "Rigidity", "Flux_W", "Status"]
    results = []
    
    base_degradation_rate = 0.85
    recovery_efficiency = 0.92
    
    for i in range(1, steps + 1):
        efficiency = (base_degradation_rate * (1 + 0.02 * i)) * recovery_efficiency
        load = 100 + i * 5.5
        actual_eff = min(efficiency, 0.949)
        
        row = [
            i, 
            round(load, 2), 
            round(actual_eff, 4), 
            round(98.5 - i * 1.2, 2), 
            round(15.2 + i * 0.8, 2),
            "Stable" if actual_eff > 0.7 else "Unstable"
        ]
        results.append(row)
    
    return headers, results

headers, data = simulate_cycle()

# Print table manually to avoid pandas dependency
print(f"{headers[0]:<10} {headers[1]:<12} {headers[2]:<15} {headers[3]:<12} {headers[4]:<10} {headers[5]:<10}")
print("-" * 75)
for row in data:
    print(f"{row[0]:<10} {row[1]:<12} {row[2]:<15} {row[3]:<12} {row[4]:<10} {row[5]:<10}")

# Molecular properties check
mol = Chem.MolFromSmiles(monomer)
mw = Descriptors.MolWt(mol)
print(f"\nTarget Monomer MolWt: {mw:.2f} g/mol")