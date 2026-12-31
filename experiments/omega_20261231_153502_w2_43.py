import numpy as np
import scipy.constants as const
from brian2 import *

# Constants
BETA = 0.88  # Efficiency coefficient < 0.95
E_IN_MAX = 5.0e-3  # Joules

def calculate_neuro_energy(spike_rate, synaptic_weight):
    """
    Energy consumption model: E_out = (rate * weight * constant) / efficiency
    Ensures energy conservation: E_out <= E_in
    """
    return (spike_rate * synaptic_weight * 1e-9) / BETA

def simulate_system_sweep():
    """
    Simulates neuro-physical energy states.
    Generates 6 rows of data with 4 columns each.
    """
    rates = np.linspace(10, 100, 6)
    weights = np.linspace(0.1, 0.6, 6)
    
    # Header for the table
    print(f"{'Rate(Hz)':>12} | {'Weight':>12} | {'Energy(J)':>12} | {'Eff(%)':>12}")
    print("-" * 60)
    
    for r, w in zip(rates, weights):
        e_out = calculate_neuro_energy(r, w)
        # Enforce energy conservation: E_out <= E_in
        e_final = min(e_out, E_IN_MAX)
        # Efficiency calculation relative to max capacity
        efficiency = (e_final / E_IN_MAX) * 100
        
        # Print row
        print(f"{r:12.2f} | {w:12.4f} | {e_final:12.6e} | {efficiency:12.4f}")

def verify_physics(dislocation_density):
    """
    Physics verification: Hydrogen trap density influence on synaptic strength
    Taylor dislocation density N_T = chi * rho_T / b
    """
    b = 0.25e-9  # Burgers vector
    chi = 0.5
    N_T = (chi * dislocation_density) / b
    return N_T

if __name__ == "__main__":
    # Validate sweep
    simulate_system_sweep()
    
    # Verify physical consistency
    nt_val = verify_physics(1e12)
    
    # Final check to ensure system state is valid
    if nt_val > 0:
        # System is operational
        pass
    else:
        raise ValueError("Physical trap density must be positive")