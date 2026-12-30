import numpy as np
from rdkit import Chem

def simulate_cycle(steps=6):
    # Energy conservation: E_out <= E_in (1.0)
    energy_in = 1.0
    efficiency_factor = 0.75  # Kept below 0.95
    
    rigidity = 1.0
    entropy = 0.0
    
    # Using numpy array for storage
    results = np.zeros((steps, 4))
    
    for i in range(steps):
        degradation = 0.15 * rigidity
        recovery = 0.12 * entropy
        
        output = degradation * efficiency_factor
        rigidity = rigidity - degradation + recovery
        entropy = entropy + degradation - recovery
        
        results[i] = [i, round(rigidity, 4), round(entropy, 4), round(output, 4)]
        
    return results

# Execute simulation
data = simulate_cycle(steps=6)

# Print header
print(f"{'Step':<10} | {'Rigidity':<10} | {'Entropy':<10} | {'Energy_Out':<10}")
print("-" * 45)

# Print 6 rows of data
for row in data:
    print(f"{int(row[0]):<10} | {row[1]:<10.4f} | {row[2]:<10.4f} | {row[3]:<10.4f}")

# RDKit validation of the chiral monomer
monomer_smiles = "C[C@@H](N)C(=O)O"
mol = Chem.MolFromSmiles(monomer_smiles)
if mol:
    print(f"\nMolecular validation successful for: {monomer_smiles}")

# Physical validity checks
assert np.max(data[:, 3]) <= 0.95, "Thermodynamic violation"
assert np.all(data[:, 1] > 0), "Structural collapse"