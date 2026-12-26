import numpy as np
from brian2 import *
from rdkit import Chem

# Simulation of the degradation-regeneration cycle
# Paradox: System efficiency < 95% due to entropy production in phase transition
def simulate_cycle(cycles=10):
    # Using list of lists instead of pandas
    headers = ['Cycle', 'Stored_Energy', 'Degrade_Rate', 'Regen_Rate', 'Efficiency_%']
    data = []
    energy_store = 100.0
    
    for i in range(cycles):
        # Degradation phase (Rigid -> Fluid)
        degradation = np.random.uniform(0.05, 0.12)
        energy_store -= degradation * energy_store
        
        # Regeneration phase (Fluid -> Rigid)
        regeneration = degradation * 0.85 # Efficiency loss
        energy_store += regeneration * 50
        
        efficiency = (regeneration / degradation) * 100
        data.append([i, round(energy_store, 2), round(degradation, 4), round(regeneration, 4), round(efficiency, 2)])
    
    return headers, data

# Execution
headers, results = simulate_cycle(6)

# Print table manually to avoid pandas dependency
print(f"{headers[0]:<8} | {headers[1]:<15} | {headers[2]:<12} | {headers[3]:<12} | {headers[4]:<10}")
print("-" * 75)
for row in results:
    print(f"{row[0]:<8} | {row[1]:<15} | {row[2]:<12} | {row[3]:<12} | {row[4]:<10}")

# Chemical representation of the active site
mol = Chem.MolFromSmiles('[In+3].[In+3].[Se-2].[Se-2].[Se-2]')
print(f"\nActive Molecule SMILES: {Chem.MolToSmiles(mol)}")