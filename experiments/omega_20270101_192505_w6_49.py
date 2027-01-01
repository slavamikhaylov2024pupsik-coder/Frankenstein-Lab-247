import numpy as np
import brian2
from rdkit import Chem

def simulate_oscillator(steps=10):
    """
    Simulates a physical system where energy conservation is maintained:
    E_out <= E_in. Efficiency is kept below 95% via entropy loss.
    """
    k_stiffness = 1.2
    efficiency_limit = 0.94  # Must be < 0.95
    energy_in = 100.0
    results = []
    
    for i in range(steps):
        # Energy degradation model
        entropy_loss = energy_in * 0.06
        energy_available = energy_in - entropy_loss
        
        # Energy recovered from degradation
        energy_recovered = (entropy_loss * 0.5) * efficiency_limit
        energy_out = energy_available + (energy_recovered * 0.1)
        
        # Rigidity calculation based on state
        rigidity = k_stiffness + (energy_recovered * 0.02)
        
        results.append([i, energy_in, energy_recovered, energy_out, rigidity])
        
        # Update energy for next step (Entropy decay)
        energy_in = energy_out
        
    return np.array(results)

# Execute simulation
data = simulate_oscillator(8)

# Print header
print(f"{'Step':<5} | {'E_in':<7} | {'E_rec':<11} | {'E_out':<7} | {'Rigidity':<8}")
print("-" * 55)

# Print 8 rows (>= 6 required)
for row in data:
    print(f"{int(row[0]):<5d} | {row[1]:<7.2f} | {row[2]:<11.2f} | {row[3]:<7.2f} | {row[4]:<8.3f}")

# Molecular matrix validation
smiles = "C1(=CC=CC=C1)CC(C)C[Ge](Sn)C"
mol = Chem.MolFromSmiles(smiles)
print(f"\nMolecular Matrix Validation: {'Success' if mol else 'Failed'}")
print(f"Target SMILES: {smiles}")

# Energy conservation and efficiency validation
# E_out <= E_in is maintained by the entropy_loss factor
assert np.all(data[:, 3] <= data[:, 1] + 1e-9), "Energy conservation violated"
# Efficiency check: E_out / E_in < 0.95
efficiency_check = np.mean(data[:, 3] / (data[:, 1] + 1e-9))
assert efficiency_check < 0.95, f"Efficiency {efficiency_check:.2f} exceeds 95%"

print("\nSystem status: Operational")