import numpy as np
from brian2 import *

# NPAT System Constants
N_NODES = 100
ENERGY_IN_BASE = 5.0e-9  # Joules
EFFICIENCY = 0.92

def calculate_npat_output(input_spike_rate, curvature_radius):
    """
    Simulates the energy transduction efficiency of the Neuro-Photonic interface.
    E_out = E_in * Efficiency * Coupling_Factor(curvature, spike_rate)
    """
    coupling_factor = np.exp(-1.0 / (curvature_radius * 0.1)) * (1.0 / (1.0 + 0.05 * input_spike_rate))
    energy_out = ENERGY_IN_BASE * EFFICIENCY * coupling_factor
    return energy_out

def run_simulation():
    spike_rates = np.linspace(10, 100, 6)
    curvature_radii = np.linspace(0.5, 5.0, 4)
    
    header = f"{'Rate(Hz)':<12}"
    for cr in curvature_radii:
        header += f"{'R='+str(cr):<15}"
    print(header)
    print("-" * len(header))
    
    for sr in spike_rates:
        row_str = f"{sr:<12.1f}"
        for cr in curvature_radii:
            e_out = calculate_npat_output(sr, cr)
            row_str += f"{e_out:<15.2e}"
        print(row_str)

e_test = calculate_npat_output(50, 2.0)
assert e_test <= ENERGY_IN_BASE, "Energy Conservation Violation"
assert (e_test / ENERGY_IN_BASE) <= EFFICIENCY, "Efficiency Bound Violation"

run_simulation()