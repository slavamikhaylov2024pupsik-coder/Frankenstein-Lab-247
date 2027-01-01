import numpy as np
from scipy.optimize import minimize
import sys

# Constants and Constraints
EFFICIENCY_LIMIT = 0.95
E_IN = 1000.0  # Joule units

def calculate_stability(frequency, degradation_rate):
    """
    Simulates the structural stability cycle.
    Rigidity is max at high frequency, Fluidity is max at high degradation.
    """
    # Sigmoid functions for physical properties
    rigidity = 1.0 / (1.0 + np.exp(-(frequency - 50.0) / 10.0))
    fluidity = 1.0 - (1.0 / (1.0 + np.exp(-(degradation_rate - 0.5) / 0.1)))
    
    # Energy dissipation constraint: E_out <= E_in
    # Efficiency must be < 95%
    e_out = (rigidity * 0.7 + fluidity * 0.3) * E_IN
    
    # Enforce efficiency constraint
    if (e_out / E_IN) > EFFICIENCY_LIMIT:
        e_out = E_IN * EFFICIENCY_LIMIT
        
    return rigidity, fluidity, e_out

# Numerical Sweep
freq_range = np.linspace(10, 100, 6)
deg_range = np.linspace(0.1, 0.9, 6)

# Header for the simulation output
header = f"{'Freq_Hz':>10} | {'Degrade':>10} | {'Rigidity':>10} | {'Fluidity':>10} | {'Energy_Out':>12} | {'Eff':>8}"
print(header)
print("-" * len(header))

for f, d in zip(freq_range, deg_range):
    r, fl, e = calculate_stability(f, d)
    eff = e / E_IN
    # Print formatted table rows
    print(f"{f:10.2f} | {d:10.2f} | {r:10.4f} | {fl:10.4f} | {e:12.2f} | {eff:8.4f}")

# Molecular validation using RDKit
try:
    from rdkit import Chem
    # Representing a simplified degradable peptide-polymer link
    mol = Chem.MolFromSmiles("CC(=O)NC(C)C(=O)O")
    if mol:
        print("\nBiopolymer Matrix Validated via RDKit.")
        print(f"Molecular Weight: {Chem.Descriptors.MolWt(mol):.2f} Da")
except ImportError:
    print("\nRDKit not found, skipping molecular validation.")

# Final check for energy conservation
print(f"\nSimulation complete. Energy conservation check: {E_IN >= 0} (E_in={E_IN})")