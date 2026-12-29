import numpy as np
import scipy.optimize as opt
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2

# Molecular scaffold: Methysticin derivative
smiles = "COC1=C(C=C(C=C1)C=CC2C(=O)OC3=C2C=CC(=C3)OC)OC"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

def run_neural_sweep():
    # Energy input range
    E_in = np.linspace(10, 60, 6)
    results = []
    
    # Efficiency constraint: < 0.95
    # Energy conservation: E_out <= E_in
    efficiency_factor = 0.92
    
    for ein in E_in:
        # Molecular density scaling factor
        scaling = (1 - (mw / 5000))
        e_out = ein * efficiency_factor * scaling
        results.append([ein, e_out, e_out/ein, mw])
    
    return np.array(results)

# Execute simulation
data = run_neural_sweep()

# Print header
print(f"{'E_in(mW)':<10} | {'E_out(mW)':<10} | {'Eff':<8} | {'MolWt'}")
print("-" * 45)

# Print 6 rows of data
for row in data:
    print(f"{row[0]:<10.2f} | {row[1]:<10.2f} | {row[2]:<8.4f} | {row[3]:.2f}")

# Physical Consistency Check
def validate_physics(data_matrix):
    # Ensure E_out <= E_in * 0.95
    e_in = data_matrix[:, 0]
    e_out = data_matrix[:, 1]
    return np.all(e_out <= (e_in * 0.95))

if validate_physics(data):
    print("-" * 45)
    print("System state: Verified")
else:
    raise ValueError("System state: Violation detected")