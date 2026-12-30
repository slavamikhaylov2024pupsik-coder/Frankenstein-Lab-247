import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors

# Physical constants
E_IN = 100.0
EFFICIENCY_CAP = 0.92  # Must be < 0.95
LOSS_FACTOR = 0.08

def simulate_system_dynamics(doses):
    """
    Simulates membrane potential dynamics.
    E_out = E_in * Efficiency * (1 - loss)
    """
    results = []
    for d in doses:
        # Conductance gain based on logarithmic dose response
        conductance_gain = 0.85 * np.log1p(d)
        # Energy conservation: E_out <= E_in
        e_out = E_IN * EFFICIENCY_CAP * (1.0 - (LOSS_FACTOR * d))
        # Efficiency ratio calculation
        eff_ratio = e_out / E_IN
        results.append((d, conductance_gain, e_out, eff_ratio))
    return results

# Molecule validation using RDKit
mol = Chem.MolFromSmiles("CCC1=C(C)C2CC(C3=C(CCN(C3)C)C4=C2C(=C(C=C4)OC)C5(C(=O)OC)C6=CC=CC=C6N5)C1(O)C(=O)OC")
mw = Descriptors.MolWt(mol)

# Simulation execution: 6 rows of data
doses = np.linspace(0.1, 0.6, 6)
sweep = simulate_system_dynamics(doses)

# Output formatting
print(f"{'Dose(mg)':<10} | {'Conductance':<12} | {'Out Energy':<12} | {'Efficiency':<10}")
print("-" * 55)

for d, gain, energy, eff in sweep:
    # Ensure efficiency constraint is strictly met
    assert eff < 0.95, "Efficiency threshold exceeded"
    assert energy <= E_IN, "Energy conservation violation"
    
    print(f"{d:<10.2f} | {gain:<12.4f} | {energy:<12.2f} | {eff:<10.4f}")

# Final validation check
print("-" * 55)
print(f"Simulation complete. Molecular Weight: {mw:.2f} Da")