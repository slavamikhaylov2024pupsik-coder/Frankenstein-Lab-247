import numpy as np
from scipy import integrate
from rdkit import Chem

k = 0.85 

def simulate_cycle(steps=10):
    data = []
    concentration = 0.5
    for t in range(steps):
        degradation_rate = 0.02 * concentration
        current_I = k * degradation_rate * 100 
        
        efficiency = min(0.94, (current_I / (current_I + 0.1)))
        
        status = "Stable" if efficiency < 0.95 else "Critical"
        data.append((t, round(concentration, 4), round(current_I, 3), round(efficiency, 3), status))
        
        concentration -= degradation_rate * 0.5 
        if concentration < 0.01: concentration = 0.5 
        
    return data

results = simulate_cycle(10)
print(f"{'Step':<6} {'Concentration':<15} {'Current_nA':<12} {'Efficiency':<12} {'Status':<10}")
for row in results:
    print(f"{row[0]:<6} {row[1]:<15} {row[2]:<12} {row[3]:<12} {row[4]:<10}")

smiles_scaffold = "CC(C(=O)O)OC(=O)C" 
mol = Chem.MolFromSmiles(smiles_scaffold)
print(f"\nScaffold Monomer SMILES: {smiles_scaffold} (Valid RDKit: {mol is not None})")