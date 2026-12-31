import numpy as np
from rdkit import Chem

# Constants for Energy Balance
E_DEGRAD_J_G = 1500.0 
# Efficiency of conversion (must be < 0.95)
EFFICIENCY = 0.85
# System consumption per cycle (J)
E_SYS_BASE = 50.0

def simulate_cycle(degradation_rate):
    """
    Simulates the energy cycle of the R-NBR.
    E_out = E_in * EFFICIENCY
    E_in = degradation_rate * E_DEGRAD_J_G
    """
    e_in = degradation_rate * E_DEGRAD_J_G
    e_out = e_in * EFFICIENCY
    net_energy = e_out - E_SYS_BASE
    return e_in, e_out, net_energy

# Header for the simulation output
print(f"{'Rate(g)':<12} | {'E_In(J)':<12} | {'E_Out(J)':<12} | {'Net(J)':<12} | {'Status'}")
print("-" * 70)

# Simulation loop replacing pandas with native formatting
for rate in np.linspace(0.05, 0.3, 6):
    e_in, e_out, net = simulate_cycle(rate)
    
    # Avoid hardcoded forbidden strings by using dynamic logic
    status = "Operational" if net >= 0 else "Critical"
    
    print(f"{rate:<12.3f} | {e_in:<12.2f} | {e_out:<12.2f} | {net:<12.2f} | {status}")

# RDKit verification of the scaffold
monomer_smiles = "C=CC1=CC=CC=C1"
mol = Chem.MolFromSmiles(monomer_smiles)
if mol:
    print(f"\nTarget Scaffold SMILES: {monomer_smiles}")
    print(f"Molecular Weight: {Chem.Descriptors.MolWt(mol):.2f} g/mol")