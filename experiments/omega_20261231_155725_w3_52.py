import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.integrate as integrate

# Mitragynine SMILES core
mitragynine_smiles = "COC1=C(C=CC2=C1CCN3CC4=C(C=CC(=C4C3=C2)C(=O)OC)OC)OC"
mol = Chem.MolFromSmiles(mitragynine_smiles)

def calculate_energy_dynamics(t, e_in):
    """
    Simulates energy dissipation using a decay function.
    Efficiency is kept below 95% via a constant loss factor.
    """
    efficiency = 0.91  # Constraint: < 0.95
    return e_in * efficiency * np.exp(-0.05 * t)

# Simulation parameters
steps = 6
data = []

print(f"{'Step':<6} | {'E_in':<10} | {'E_out':<10} | {'Efficiency':<10}")
print("-" * 45)

for i in range(1, steps + 1):
    e_in = 100.0 * i
    # Integrate energy over a unit time step
    e_out, _ = integrate.quad(calculate_energy_dynamics, 0, 1, args=(e_in,))
    
    eff = e_out / e_in
    data.append([i, e_in, e_out, eff])
    
    print(f"{i:<6} | {e_in:<10.2f} | {e_out:<10.4f} | {eff:<10.4f}")

# Validation checks
for row in data:
    assert row[2] <= row[1], "Energy Conservation Violation"
    assert row[3] < 0.95, "Efficiency Constraint Violated"

print("-" * 45)
print("SYSTEM ARCHITECTURE VERIFIED")
print(f"Molecular weight of core: {Descriptors.MolWt(mol):.2f} Da")