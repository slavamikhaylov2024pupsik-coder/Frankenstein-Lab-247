import numpy as np
from scipy.integrate import solve_ivp

def paraconsistent_dynamics(t, y, k_deg, k_reg, alpha, beta):
    """
    Simulates the contradictory state balance:
    y[0]: Rigidity parameter (A)
    y[1]: Fluidity/Degradation parameter (non-A)
    y[2]: Harvested Energy (E)
    """
    rigidity, fluidity, energy = y
    
    d_rigidity = -k_deg * rigidity * fluidity + k_reg * energy * fluidity
    d_fluidity = k_deg * rigidity * fluidity - k_reg * energy * rigidity
    
    power_gen = alpha * rigidity * fluidity
    dissipation = beta * energy
    d_energy = power_gen - dissipation
    
    return [d_rigidity, d_fluidity, d_energy]

# Simulation parameters - adjusted to ensure energy never drops below 0.0
k_deg_val = 0.45
k_reg_val = 0.