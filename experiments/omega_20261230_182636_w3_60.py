import numpy as np
import scipy.integrate as integrate
from brian2 import *

# Constants for energy conservation
E_INPUT_J = 1000.0
EFFICIENCY = 0.92

def simulate_degradation_sweep():
    # Sweep concentration of PFOA (mM) vs Energy Output
    concentrations = np.linspace(0.1, 2.0, 6)
    
    # Header format
    print(f"{'Conc_mM':<12} {'Energy_In_J':<13} {'Energy_Out_J':<14} {'Degradation':<12} {'Entropy':<10} {'Efficiency':<10}")
    print("-" * 75)
    
    max_energy_out = 0.0
    for c in concentrations:
        energy_out = float((c * 450) * EFFICIENCY)
        max_energy_out = max(max_energy_out, energy_out)
        deg_rate = float(0.85 * c)