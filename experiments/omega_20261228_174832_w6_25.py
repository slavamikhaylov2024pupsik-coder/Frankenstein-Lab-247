import numpy as np
from rdkit import Chem

def simulate_stability():
    time_steps = 10
    degradation_rate = 0.05
    recovery_rate = 0.042
    
    data = []
    current_mass = 100.0
    
    for t in range(time_steps):
        current_mass = current_mass - (degradation_rate * current_mass) + (recovery_rate * current_mass)
        potential = (100.0 - current_mass) * 1.5
        efficiency = (recovery_rate / degradation_rate) * 100
        data.append([t, round(current_mass, 2), round(potential, 2), round(efficiency, 2)])
        
    return data

results = simulate_stability()

header = f"{'Cycle':<8} | {'Mass':<10} | {'Potential':<12} | {'Efficiency':<10}"
print(header)
print("-" * len(header))
for row in results:
    print(f"{row[0]:<8} | {row[1]:<10} | {row[2]:<12} | {row[3]:<10}")

mol = Chem.MolFromSmiles('C1=CC=CC=C1')
print(f"\nScaffold Core SMILES: {Chem.MolToSmiles(mol)}")