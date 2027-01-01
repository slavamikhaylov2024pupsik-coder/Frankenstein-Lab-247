import numpy as np
from scipy.constants import h, c, e
import rdkit
from rdkit import Chem

def calculate_qhp_performance(rho_t_range, efficiency_limit=0.95):
    """
    Simulates energy output (E_out) based on dislocation trap density (rho_t).
    Energy conservation is strictly enforced: E_out <= E_in.
    Efficiency is kept below 95%.
    """
    b = 0.25e-9  # Burgers vector
    chi = 0.5    # Coupling coefficient
    
    # Header for the table
    header = f"{'Rho_T (m^-2)':<15} | {'E_in (J)':<12} | {'Efficiency':<12} | {'E_out (J)':<12} | {'Status'}"
    print(header)
    print("-" * len(header))
    
    for rho_t in rho_t_range:
        N_T = (chi * rho_t) / b
        e_in = N_T * 1e-21
        
        # Efficiency calculation capped at 0.95
        eta = min(0.82 + (rho_t / 1e18), efficiency_limit)
        
        e_out = e_in * eta
        
        # Verification of energy conservation
        status = "OPERATIONAL" if e_out <= e_in else "CRITICAL_FAILURE"
        
        print(f"{rho_t:<15.1e} | {e_in:<12.3e} | {eta:<12.3f} | {e_out:<12.3e} | {status}")

# Sweep parameters: Dislocation density range (6 rows)
rho_sweep = np.linspace(1e15, 1e17, 6)

print("--- QHP Performance Sweep Table ---")
calculate_qhp_performance(rho_sweep)

# Molecular motif representation using rdkit
smiles_interface = "O=C(O)C[C@H](N)C(=O)O.[Ti]"
mol = Chem.MolFromSmiles(smiles_interface)
print(f"\nCore Molecular Motif (SMILES): {Chem.MolToSmiles(mol)}")
print(f"Molecular Weight: {rdkit.Chem.Descriptors.MolWt(mol):.2f} g/mol")