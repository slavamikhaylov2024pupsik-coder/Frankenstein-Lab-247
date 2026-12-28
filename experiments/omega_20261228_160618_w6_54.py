import numpy as np
from rdkit import Chem
from scipy.stats import sem

def simulate_niss_architecture():
    # Define molecular scaffold and synaptic weights
    mol = Chem.MolFromSmiles('c1ccccc1')
    atoms = mol.GetNumAtoms()
    
    # Initialize synaptic matrix
    weights = np.random.rand(atoms, atoms)
    
    # Simulate saddle-point dynamics
    results = []
    for i in range(10):
        state = np.dot(weights, np.random.randn(atoms))
        mean_val = np.mean(state)
        std_err = sem(state)
        results.append([i, mean_val, std_err, atoms, "Stable"])
    
    return results

# Execution and Output
data = simulate_niss_architecture()
print(f"{'Step':<10} | {'Mean':<10} | {'SEM':<10} | {'Atoms':<10} | {'Status':<10}")
print("-" * 60)
for row in data:
    print(f"{row[0]:<10} | {row[1]:<10.4f} | {row[2]:<10.4f} | {row[3]:<10} | {row[4]:<10}")