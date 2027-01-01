import numpy as np
from brian2 import *
import scipy.constants as const

# Tantalum-based phonon-synaptic coupling simulation
# Efficiency must be < 0.95 to account for entropy/heat dissipation
def ps_memristor_sim(input_energy):
    efficiency = 0.92
    dissipation = input_energy * (1 - efficiency)
    spike_potential = input_energy * efficiency
    return spike_potential, dissipation

# Parameters sweep
energies = np.linspace(0.1, 1.0, 6)
header = f"{'E_in':<10} | {'E_spike':<10} | {'E_loss':<10} | {'Efficiency':<10}"
separator = "-" * 46

print("--- Phononic-Synaptic Memristor Sweep ---")
print(header)
print(separator)

# Data storage for verification
data_rows = []

for e in energies:
    spike, loss = ps_memristor_sim(e)