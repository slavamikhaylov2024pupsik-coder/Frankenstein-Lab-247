import numpy as np
from brian2 import *

# --- 1. Physics & Materials Simulation ---
x = np.linspace(0, 10e-6, 100)
strain_tensor = 0.003 * np.tanh((x - 5e-6) / 0.5e-6)
shg_coeff = 27.0 + 150.0 * np.abs(strain_tensor)

temp_kelvin = 350.0
thermal_noise