import numpy as np
import scipy.constants as const
from brian2 import *

# Simulation of a thermal-gated energy transfer system
# Energy conservation: E_out <= E_in
# Efficiency constraint: < 95%

def run_thermal_simulation(n_steps=6):
    # Initialize input power levels (Watts)
    power_in = np.linspace(100.0, 500.0, n_steps)
    
    # Thermal resistance coefficient (K/W)
    thermal_res = 0.02 * np.linspace(1.0, 2.5, n_steps)
    
    # Calculate heat dissipation based on thermal resistance
    # Heat loss must be positive to ensure E_out <= E_in
    heat_loss = (power_in * thermal_res) * 0.15
    
    # Calculate output energy
    energy_out = power_in - heat_loss
    
    # Calculate efficiency
    efficiency = energy_out / power