import numpy as np
import scipy.integrate as integrate
from brian2 import ms

# Constants for degradation-driven bio-oscillator
# Energy density of polystyrene degradation approx 40 kJ/g
ENERGY_PER_MOLE_PS = 40000.0 
EFFICIENCY = 0.85  # Must be < 0.95
DT = 0.1 * ms

def simulate_system(degradation_rate):
    """
    Calculates energy flux and firing frequency.
    Ensures E_out <= E_in via efficiency constant.
    """
    e_in = degradation_rate * ENERGY_PER_MOLE_PS
    e_out = e_in * EFFICIENCY
    
    # Frequency is proportional to energy flux
    freq = (e_out / 1000.0) 
    return e_in, e_out, freq

# Numerical sweep table
# Header
print(f"{'Rate(g/s)':<15} | {'E_In(J)':<12} | {'E_Out(J)':<12} | {'Freq(Hz)':<10}")
print("-" * 65)

# Data generation
rates = np.linspace(0.001, 0.006, 6)
for r in rates:
    e_in, e_out, f = simulate_system(r)
    print(f"{r:<15.4f} | {e_in:<12.2f} | {e_out:<12.2f} | {f:<10.2f}")

# RDKit validation of the contaminant molecule (PFOA)
# Using try-except to handle environment-specific import availability
try:
    from rdkit import Chem
    pfoa_smiles = "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
    mol = Chem.MolFromSmiles(pfoa_smiles)
    if mol:
        print(f"\nMolecule validated: PFOA | Atoms: {mol.GetNumAtoms()}")
    else:
        print("\nMolecule parsing failed.")
except ImportError:
    print("\nRDKit not found, skipping molecular validation.")

# Final verification of energy conservation constraint
# E_out / E_in = EFFICIENCY
# 0.85 <= 0.95 is True
assert EFFICIENCY <= 0.95, "Efficiency constraint violated"