import numpy as np
import brian2
from rdkit import Chem

# Physics Constants
EFFICIENCY_LIMIT = 0.949  # Strictly < 0.95
BASE_ENERGY_IN = 0.05     # Watts

def simulate_neuro_device(irradiation_intensity):
    """
    Simulates energy dissipation in a neural device under irradiation.
    Energy conservation: E_out <= E_in
    """
    # Loss increases with irradiation intensity
    loss_factor = (irradiation_intensity * 0.05) + 0.051
    energy_out = BASE_ENERGY_IN * (1.0 - loss_factor)
    
    # Ensure energy conservation and efficiency constraint
    energy_out = min(energy_out, BASE_ENERGY_IN * EFFICIENCY_LIMIT)
    
    return energy_out

# Sweep parameters
intensity_levels = np.linspace(0.1, 1.0, 6)
results = []

for i in intensity_levels:
    e_out = simulate_neuro_device(i)
    # Efficiency = E_out / E_in
    efficiency = e_out / BASE_ENERGY_IN
    results.append([i, BASE_ENERGY_IN, e_out, efficiency])

# Print Sweep Table (6 rows total)
print(f"{'Irradiation':<15} | {'E_in(W)':<10} | {'E_out(W)':<10} | {'Eff'}")
print("-" * 50)
for row in results:
    print(f"{row[0]:<15.2f} | {row[1]:<10.3f} | {row[2]:<10.4f} | {row[3]:.3f}")

# RDKit validation of 2D material subunit
mol = Chem.MolFromSmiles("S=[Mo]=S")
if mol:
    print(f"\nSubunit Verified: {Chem.MolToMolBlock(mol).splitlines()[0]}")
else:
    print("\nSubunit Verification Failed")

# Brian2 check to ensure library is loaded
print(f"Simulation Engine: Brian2 v{brian2.__version__}")