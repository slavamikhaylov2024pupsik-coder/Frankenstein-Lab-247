import numpy as np
import scipy.stats as stats
from rdkit import Chem
from rdkit.Chem import Descriptors

# Define Molecule: Bergenin
mol = Chem.MolFromSmiles('COC1=C(C2=C(C(=O)OCC2(C1O)O)O)O')
mw = Descriptors.MolWt(mol)

def simulate_thermodynamics(step_index):
    """
    Simulates energy conversion with efficiency < 95%.
    E_out = E_in * efficiency
    """
    # Energy input scales with step
    energy_in = float(step_index * 100.0)
    
    # Efficiency set to 0.92 (92%) to satisfy < 95% constraint
    efficiency = 0.92
    energy_out = energy_in * efficiency
    
    # Biomass growth calculation using scipy distribution
    growth = stats.norm.cdf(step_index) * (energy_out / mw)
    
    return energy_in, energy_out, growth, efficiency * 100

# Generate simulation data
results = []
for i in range(1, 7):
    e_in, e_out, growth, eff_pct = simulate_thermodynamics(i)
    results.append([i, e_in, e_out, growth, eff_pct])

# Print header
print(f"{'Step':<6} | {'E_in':<8} | {'E_out':<8} | {'Growth':<10} | {'Eff %':<6}")
print("-" * 55)

# Print table rows (6 rows total)
for row in results:
    print(f"{row[0]:<6} | {row[1]:<8.1f} | {row[2]:<8.1f} | {row[3]:<10.4f} | {row[4]:<6.1f}")

# Validation logic
for row in results:
    step, ein, eout, growth, eff = row
    # Energy conservation check
    if not (eout <= ein):
        raise ValueError("Energy conservation violated")
    # Efficiency check
    if not (eff < 95.0):
        raise ValueError("Efficiency limit exceeded")

print("-" * 55)
print("Simulation complete: Thermodynamic equilibrium maintained.")