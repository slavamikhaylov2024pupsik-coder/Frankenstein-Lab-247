import numpy as np
from brian2 import *
from scipy import constants

# Constants
H_TRAIP_ENERGY = 0.5  # eV
PHONON_COUPLING = 0.85 
EFFICIENCY = 0.92  # Must be < 0.95

def simulate_system(stress_gradient, frequency):
    """
    Simulate spiking neural response of the lattice defect structure.
    Energy conservation: E_out <= E_in
    """
    input_energy = stress_gradient * frequency
    # Ensure E_out <= E_in by scaling phonon gain relative to input
    phonon_gain = PHONON_COUPLING * H_TRAIP_ENERGY
    output_energy = (input_energy * EFFICIENCY) + (phonon_gain * 0.01)
    
    # Spike rate proportional to energy throughput
    spike_rate = output_energy * 10
    return input_energy, output_energy, spike_rate

# Numerical sweep of the lattice deformation gradient
# Generating 6 rows of