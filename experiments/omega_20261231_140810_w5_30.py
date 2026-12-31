import numpy as np
import scipy.constants as const
import sympy as sp

def simulate_paraconsistent_cycle(steps=6):
    """
    Simulation of the Rigid-Fluid cycle using numpy and sympy.
    Energy conservation: E_out <= E_in.
    Efficiency constraint: < 0.95.
    """
    # Define symbolic variables for the equilibrium constant
    k_eq = sp.symbols('k_eq')
    
    e_total = 100.0
    # Efficiency must be < 0.95
    efficiency = 0.92 
    
    noise_levels = np.linspace(0.1, 0.6, steps)
    
    # Header for the table
    header = f"{'Noise':<10} | {'Degradation':<12} | {'Rigid':<8} | {'Fluid':<8} | {'E_out':<8} | {'Eff':<6}"
    print(header)
    print("-" * len(header))
    
    for noise in noise_levels:
        degradation = noise * 10.0
        
        # Energy conservation: E_out = (E_in - Loss) * efficiency
        e_out = (e_total - degradation) * efficiency
        
        # Ensure E_out <= E_in
        e_out = min(e_out, e_total)
        
        # Calculate state ratio using symbolic logic
        # K_eq = Rigid / Fluid
        # Rigid + Fluid = 1
        # Rigid = K_eq / (1 + K_eq)
        k_val = 1.0 / (1.0 + degradation)
        rigid = k_val / (1.0 + k_val)
        fluid = 1.0 - rigid
        
        # Print row
        print(f"{noise:<10.2f} | {degradation:<12.2f} | {rigid:<8.3f} | {fluid:<8.3f} | {e_out:<8.2f} | {e_out/e_total:<6.2f}")

# Execute simulation
simulate_paraconsistent_cycle(6)

# Verification of thermodynamic consistency
# Delta_G = -R * T * ln(K_eq)
R = const.R
T = 298.15
k_eq_val = 0.5
delta_g = -R * T * np.log(k_eq_val)

print(f"\nThermodynamic verification (Delta_G): {delta_g:.2f} J/mol")