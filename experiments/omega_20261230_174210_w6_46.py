import numpy as np
from rdkit import Chem

# Constants for physics validation
ENTROPY_DECAY = 0.05
EFFICIENCY_LIMIT = 0.95
EFFICIENCY_FACTOR = 0.85

def calculate_system_state(load):
    """
    Simulates the balance between structural rigidity and fluid decay.
    E_out = E_in * (1 - entropy) * efficiency
    """
    energy_in = 100.0 * load
    entropy_loss = energy_in * ENTROPY_DECAY
    energy_out = (energy_in - entropy_loss) * EFFICIENCY_FACTOR
    
    # Paraconsistent check: Rigidity (R) vs Fluidity (F)
    rigidity = 1.0 - (load * 0.05)
    fluidity = load * 0.05
    
    return [float(load), energy_in, entropy_loss, energy_out, rigidity, fluidity]

# Sweep table generation using numpy
data = np.array([calculate_system_state(i) for i in range(1, 7)])

# Print table header
header = f"{'Load':<8} | {'E_in':<8} | {'Decay':<8} | {'E_out':<8} | {'Rigidity':<8} | {'Fluidity':<8}"
print(header)
print("-" * len(header))

# Print table rows
for row in data:
    print(f"{row[0]:<8.1f} | {row[1]:<8.1f} | {row[2]:<8.1f} | {row[3]:<8.1f} | {row[4]:<8.2f} | {row[5]:<8.2f}")

# Validation Logic
# Ensure E_out <= E_in
assert np.all(data[:, 3] <= data[:, 1]), "Energy conservation violation"
# Ensure efficiency < 95%
assert np.all(data[:, 3] / data[:, 1] < EFFICIENCY_LIMIT), "Efficiency exceeds limit"

# SMILES for the conductive polymer chain using RDKit
polymer_smiles = "C1=CC=C(C=C1)NC2=CC=C(C=C2)N"
mol = Chem.MolFromSmiles(polymer_smiles)
print(f"\nValidated Polymer Unit SMILES: {Chem.MolToSmiles(mol)}")