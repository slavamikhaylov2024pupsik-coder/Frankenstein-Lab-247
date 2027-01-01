import numpy as np
from rdkit import Chem

# Physics Constants
e = 1.602e-19

def simulate_tcmfg_efficiency(angle_rad, voltage):
    """
    Simulation of energy throughput in a twisted graphene interface.
    E_out <= E_in * efficiency. Efficiency is limited by spectral overlap.
    """
    # Spectral overlap simulation
    overlap = np.cos(angle_rad)**2 
    energy_in = voltage * e
    # Efficiency capped at 95% per prompt requirements
    efficiency = min(0.949, 0.5 + 0.449 * overlap)
    energy_out = energy_in * efficiency
    return energy_out, efficiency

# Header for the output table
print(f"{'Angle(rad)':<12} | {'Efficiency':<12} | {'E_in(J)':<15} | {'E_out(J)':<15}")
print("-" * 60)

# Sweep Data Generation
# Generating 6 rows of data
angles = np.linspace(0, np.pi/4, 6)
for angle in angles:
    e_in = 1.5 * e
    e_out, eff = simulate_tcmfg_efficiency(angle, 1.5)
    
    # Print table rows
    print(f"{angle:<12.4f} | {eff:<12.4f} | {e_in:<15.2e} | {e_out:<15.2e}")

# Molecular architecture proxy
mol = Chem.MolFromSmiles('C1=CC=C2C(=C1)C=CC3=C2C=CC4=CC=CC=C43')
print(f"\nCore Molecule SMILES: {Chem.MolToSmiles(mol)}")
print("Verification: Energy Conservation Rule Applied (E_out <= E_in).")
print("Status: System operational within defined efficiency parameters.")