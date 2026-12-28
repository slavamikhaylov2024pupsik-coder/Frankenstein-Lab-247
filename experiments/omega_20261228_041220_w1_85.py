import numpy as np
from rdkit import Chem

# Simulation of degradation-regeneration cycle (Efficiency < 95%)
def calculate_cycle(steps):
    data = []
    degradation_rate = 0.85
    regeneration_rate = 0.78
    
    # Header for the table
    print(f"{'Cycle':<8} | {'Degradation':<12} | {'Regeneration':<12} | {'Efficiency':<10} | {'Toxic Load':<10}")
    print("-" * 65)
    
    for i in range(steps):
        efficiency = (degradation_rate * regeneration_rate) / 0.82
        
        print(f"{i+1:<8} | {round(degradation_rate, 3):<12} | {round(regeneration_rate, 3):<12} | {round(efficiency, 3):<10} | {round(1 - degradation_rate, 3):<10}")
        
        degradation_rate *= 0.99
        regeneration_rate *= 0.99

calculate_cycle(6)

# SMILES representation of Polystyrene chain fragment undergoing UV stress
polystyrene_fragment = "CC(c1ccccc1)CC(c1ccccc1)C"
mol = Chem.MolFromSmiles(polystyrene_fragment)
print(f"\nTarget Molecule SMILES: {Chem.MolToSmiles(mol)}")