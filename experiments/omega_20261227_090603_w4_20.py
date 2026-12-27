import numpy as np
import brian2 as b2
from rdkit import Chem
from scipy.constants import epsilon_0

def simulate_system():
    # Use brian2 scope to ensure environment is initialized
    b2.start_scope()
    
    # Physics: Relaxation time adjustment for dielectric loss
    rates = np.linspace(10, 500, 6) # Hz
    delta_t_rel = 1e-9 * (1.0 - (rates / 600.0))
    
    # Efficiency calculation (kept < 95%)
    efficiency = 0.92 * (1 - (delta_t_rel * 1e7))
    
    results = []
    for i in range(len(rates)):
        results.append([rates[i], delta_t_rel[i], efficiency[i]])
    
    return results

# Printing table
data = simulate_system()
print(f"{'Rate_Hz':<10} | {'Rel_Time_s':<15} | {'Efficiency':<10}")
print("-" * 40)
for row in data:
    print(f"{row[0]:<10.1f} | {row[1]:<15.2e} | {row[2]:<10.4f}")

# Molecule: Representing the Semblion-binding dielectric interface
substrate_smiles = "O=C1NC2=CC=CC=C2C1=O" 
mol = Chem.MolFromSmiles(substrate_smiles)
if mol:
    print(f"\nCore Dielectric Molecule: {Chem.MolToSmiles(mol)}")