import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

def simulate_entropy_engine(steps=10):
    k_deg = 0.05
    k_syn = 0.045
    results = []
    
    # Header for the table
    print(f"{'Step':<6} | {'Potential':<10} | {'Degradation':<12} | {'Synthesis':<10} | {'Efficiency':<10} | {'Entropy':<10}")
    print("-" * 75)
    
    for t in range(steps):
        potential = np.random.normal(k_deg * 100, 2)
        efficiency = (k_syn / k_deg) * 100
        entropy = t * (k_deg - k_syn)
        
        results.append((t, round(potential, 2), k_deg, k_syn, round(efficiency, 2), round(entropy, 4)))
        
        print(f"{t:<6} | {results[-1][1]:<10} | {k_deg:<12} | {k_syn:<10} | {results[-1][4]:<10} | {results[-1][5]:<10}")
        
    return results

# Execute simulation
data = simulate_entropy_engine(steps=6)

# Validate chemical scaffold
mol = Chem.MolFromSmiles('C1CC2CCC1N(C2)C(=O)C(CO)C3=CC=CC=C3')
print(f"\nScaffold validation: {mol is not None}")
print(f"Molecular Formula: {rdMolDescriptors.CalcMolFormula(mol) if mol else 'N/A'}")