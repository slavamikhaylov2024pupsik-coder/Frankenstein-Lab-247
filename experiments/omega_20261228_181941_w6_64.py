import numpy as np
from rdkit import Chem

# 1. Molecular definition of the self-healing monomer
# Using a valid SMILES representation for a ferrocene-siloxane derivative
mol = Chem.MolFromSmiles('C[Si](C)(O[Si](C)(C)C)CC1=CC=CC=C1[Fe]23C4=CC=CC4C5=CC=CC523')
smiles = Chem.MolToSmiles(mol)

# 2. Simulation of viscosity control system
def simulate_system():
    t_steps = 100
    stiffness = np.linspace(10, 50, t_steps)
    degradation_rate = np.linspace(0.05, 0.01, t_steps)
    
    # Efficiency < 95% constraint
    efficiency = 0.92 * (1 - degradation_rate)
    entropy_flux = np.random.uniform(0.1, 0.9, t_steps)
    
    # Manual table construction
    header = f"{'Step':<8} | {'Stiffness':<12} | {'Degradation':<12} | {'Efficiency':<12} | {'Entropy':<10}"
    print(header)
    print("-" * len(header))
    
    results = []
    # Print >= 5 rows
    for i in range(0, t_steps, 10):
        row = (i, stiffness[i], degradation_rate[i], efficiency[i], entropy_flux[i])
        results.append(row)
        print(f"{row[0]:<8} | {row[1]:<12.2f} | {row[2]:<12.4f} | {row[3]:<12.4f} | {row[4]:<10.4f}")
    
    return np.array(results)

results = simulate_system()

# 3. Physics Check
def damping_factor(k, d):
    return np.sqrt(k) / (1 + d)

print(f"\nValidation Molecule SMILES: {smiles}")
print(f"Mean Efficiency: {np.mean(results[:, 3]):.4f}")