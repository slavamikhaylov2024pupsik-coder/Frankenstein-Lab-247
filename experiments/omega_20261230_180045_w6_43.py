import numpy as np
from brian2 import *

# Constant: Efficiency limit
EFF_LIMIT = 0.95

def simulate_morph_gate(input_energy_joules, defect_density):
    """
    Simulation of charge diffusion through SiC defect matrix.
    Energy conservation: E_out = E_in * (1 - entropy_loss)
    """
    entropy_loss = 0.05 + (0.01 * defect_density)
    efficiency = max(0, 1 - entropy_loss)
    
    # Enforce constraints
    actual_efficiency = min(efficiency, EFF_LIMIT)
    output_energy = input_energy_joules * actual_efficiency
    
    return output_energy, actual_efficiency

# Sweep params
input_energies = np.linspace(1e-9, 6e-9, 6)
defect_levels = np.linspace