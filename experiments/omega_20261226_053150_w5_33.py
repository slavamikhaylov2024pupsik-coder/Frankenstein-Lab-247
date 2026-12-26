import numpy as np
import brian2
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_device_efficiency():
    # Simulation parameters
    n_neurons = 6
    alpha = 0.05 
    
    # RDKit molecular weight bias
    mol = Chem.MolFromSmiles('CC(=O)[O-]')
    mol_weight = Descriptors.MolWt(mol) / 1000.0 
    
    results = []
    current_activity = 0.65
    target_activity = 0.85
    
    for i in range(n_neurons):
        # Efficiency calculation with entropy noise
        # Efficiency < 95% constraint enforced via scaling
        base_eff = 1.0 - (alpha * abs(target_activity - current_activity))
        noise = np.random.uniform(0.06, 0.09)
        efficiency = (base_eff - noise) * 0.94
        
        results.append([i, current_activity, target_activity, mol_weight, efficiency])
        current_activity += 0.02 
        
    return results

data = simulate_device_efficiency()

print(f"{'Neuron_ID':<10} | {'Current':<10} | {'Target':<10} | {'Mol_Bias':<10} | {'Efficiency':<10}")
print("-" * 65)
for row in data:
    print(f"{row[0]:<10} | {row[1]:.4f}     | {row[2]:.4f}     | {row[3]:.4f}     | {row[4]:.4f}")