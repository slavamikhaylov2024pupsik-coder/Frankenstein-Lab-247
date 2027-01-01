import numpy as np
import pandas as pd
from scipy.constants import h, c, e

def calculate_qhp_performance(rho_t_range, efficiency_limit=0.95):
    """
    Simulates energy output (E_out) based on dislocation trap density (rho_t)
    and antenna radiation gain factor.
    """
    # Constants for the mechanism
    b = 0.25e-9  # Burgers vector
    chi = 0.5    # Coupling coefficient
    
    data = []
    for rho_t in rho_t_range:
        # Trap site density N_T
        N_T = (chi * rho_t) / b
        
        # Energy density from hydrogen trap release (approximate)
        e_in = N_T * 1e-21  # Joules per site
        
        # Efficiency capped at 95%
        eta = min(0.82 + (rho_t / 1e18), efficiency_limit)
        
        e_out = e_in * eta
        
        data.append({
            "Rho_T (m^-2)": f"{rho_t:.1e}",
            "E_in (J)": f"{e_in:.3e}",
            "Efficiency": f"{eta:.3f}",
            "E_out (J)": f"{e_out:.3e}",
            "Constraint": "VALID" if e_out <= e_in else "ERROR"
        })
    
    return pd.DataFrame(data)

# Sweep parameters: Dislocation density range
rho_sweep = np.linspace(1e15, 1e17, 6)
results = calculate_qhp_performance(rho_sweep)

print("--- QHP Performance Sweep Table ---")
print(results.to_string(index=False))

# SMILES representation of the Mxene-Hydrogel interface linker (e.g., Ti3C2Tx-functionalized chain)
# Representing the core coordination motif: Ti-O-C backbone with H-trapping site
smiles_interface = "O=C(O)C[C@H](N)C(=O)O.[Ti]"
print(f"\nCore Molecular Motif (SMILES): {smiles_interface}")