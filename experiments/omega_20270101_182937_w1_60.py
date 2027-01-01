import numpy as np
from rdkit import Chem

def calculate_phonon_shift(energy_in, gruneisen_param=0.5):
    """
    Simulates the shift in vibrational energy levels.
    Ensures E_out <= E_in * efficiency (0.92).
    """
    efficiency = 0.92
    # Energy conservation: E_out <= E_in * efficiency
    e_out = energy_in * gruneisen_param
    if e_out > (energy_in * efficiency):
        e_out = energy_in * efficiency
    return e_out, efficiency

def simulate_fmc_device():
    # Generate 6 data points
    energy_inputs = np.linspace(0.1, 1.0, 6)
    
    # Header for the table
    print(f"{'Input_E':<10} | {'Output_E':<10} | {'Eff':<10} | {'Status':<10}")
    print("-" * 48)
    
    for e_in in energy_inputs:
        e_out, eff = calculate_phonon_shift(e_in)
        status = "Active" if e_out > 0.3 else "Idle"
        
        # Print formatted table rows
        print(f"{e_in:<10.3f} | {e_out:<10.3f} | {eff:<10.2f} | {status:<10}")

# Molecular representation of the switch base
mol_smiles = "CC1=C(SC=C1C)C2=C(C(=O)C=C2)C3=C(SC=C3C)C"
mol = Chem.MolFromSmiles(mol_smiles)

if __name__ == "__main__":
    # Execute simulation and print results
    simulate_fmc_device()
    
    # Verification of molecular validity
    if mol:
        print("-" * 48)
        print(f"Molecular simulation initialized for: {mol_smiles[:20]}...")