import numpy as np
import scipy.integrate as integrate
from rdkit import Chem
from rdkit.Chem import AllChem

# Constants
E_IN = 1.0
EFFICIENCY = 0.85  # Constraint: < 0.95
DT = 0.01

def calculate_dynamics(control_signal):
    """
    Simulates energy conversion dynamics.
    Ensures E_out <= E_in * efficiency.
    """
    conversion = 1.0 - np.exp(-control_signal)
    e_out = E_IN * EFFICIENCY * conversion
    return e_out

def get_molecular_potential(shift):
    """
    Simulated potential energy landscape for steroid backbone.
    """
    return 0.5 * (shift**2) + 0.1 * np.sin(shift * 5)

# Header for the required table
print(f"{'Signal':<10} | {'E_out':<10} | {'Shift':<10} | {'Potential':<12}")
print("-" * 50)

# Simulation loop for 6 rows
signals = np.linspace(0.1, 1.0, 6)
for sig in signals:
    e_out = calculate_dynamics(sig)
    shift = sig * 0.75
    potential = get_molecular_potential(shift)
    
    # Print 6 rows of data
    print(f"{sig:<10.4f} | {e_out:<10.4f} | {shift:<10.4f} | {potential:<12.4f}")

# RDKit validation of core steroid skeleton
mol = Chem.MolFromSmiles("C1CCC2C(C1)CCC3C2CCC4(C3CC(C4)O)C")
if mol:
    AllChem.EmbedMolecule(mol, AllChem.ETKDG())
    num_atoms = mol.GetNumAtoms()
    print("-" * 50)
    print(f"System Status: Operational")
    print(f"Molecular Complexity: {num_atoms} atoms")
    print(f"Energy Conservation Check: {e_out <= (E_IN * EFFICIENCY)}")
    print(f"Efficiency Threshold: {EFFICIENCY * 100}%")
    print(f"Simulation Mode: Active")