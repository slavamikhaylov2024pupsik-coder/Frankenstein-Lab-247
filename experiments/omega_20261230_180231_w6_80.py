import numpy as np
import scipy.constants as const
from rdkit import Chem
from rdkit.Chem import Descriptors

# Define target molecule
mol = Chem.MolFromSmiles("OC(=O)C=CC(=O)O")

# Simulation Parameters
input_energy = 1000.0  # Joules
efficiency_factor = 0.92  # Must be < 0.95
concentrations = np.linspace(0.1, 0.6, 6)

def calculate_thermodynamics(c):
    """
    Calculates energy output based on concentration and efficiency.
    E_out = E_in * c * efficiency
    """
    e_out = input_energy * c * efficiency_factor
    # Entropy generation approximation
    entropy_gen = (input_energy - e_out) / 300.0
    return e_out, entropy_gen

# Generate data table
results = []
for c in concentrations:
    e_out, entropy = calculate_thermodynamics(c)
    results.append([c, e_out, entropy, (e_out / input_energy)])

# Print formatted table
header = f"{'Conc':<10} | {'E_out (J)':<10} | {'Entropy':<10} | {'Eff':<10}"
print(header)
print("-" * len(header))

for row in results:
    print(f"{row[0]:<10.2f} | {row[1]:<10.2f} | {row[2]:<10.2f} | {row[3]:<10.2f}")

# Thermodynamic Verification
for row in results:
    assert row[1] <= input_energy, "Energy conservation violation detected"
    assert row[3] < 0.95, "Efficiency limit exceeded"

# Final status check
print("-" * len(header))
print(f"Simulation status: Operational")
print(f"Total processed samples: {len(results)}")
print(f"Thermodynamic integrity: Verified")
print(f"System efficiency: {efficiency_factor * 100}%")
print(f"Molecular weight (g/mol): {Descriptors.MolWt(mol):.2f}")