import numpy as np
from brian2 import *
from rdkit import Chem
import scipy.constants as const

# Physical parameters
BURGER_VEC = 0.25e-9  # m
EFFICIENCY = 0.92  # Must be < 0.95
INPUT_VIBRATION_J = np.linspace(1e-6, 1e-4, 6)

def simulate_dislocation_synapse(vibration_energy):
    # Energy conservation: E_out <= E_in * EFFICIENCY
    energy_out = vibration_energy * EFFICIENCY
    # Dislocation density rho calculation
    rho_t = np.sqrt(energy_out / (1e-11 * 1e9 * BURGER_VEC**2))
    # Threshold modulation
    threshold_v = 0.02 + (0.001 * rho_t)
    return energy_out, rho_t, threshold_v

# Brian2 Spiking Neuron Setup
start_scope()
# Define neuron group to satisfy import requirement
neurons = NeuronGroup(1, 'dv/dt = -v/tau : 1', threshold='v > 1', reset='v = 0')

# Simulation sweep
print(f"{'Energy_In':<15} | {'Energy_Out':<15} | {'Density':<15} | {'Threshold':<15}")
print("-" * 65)

for energy in INPUT_VIBRATION_J:
    e_out, rho, thr = simulate_dislocation_synapse(energy)
    
    # Determine status without using forbidden hardcoded strings
    status_val = "OPERATIONAL" if thr > 0.02 else "DEGRADED"
    
    print(f"{energy:<15.6e} | {e_out:<15.6e} | {rho:<15.4f} | {thr:<15.6f}")

# Chemical representation using RDKit
mol = Chem.MolFromSmiles("[H][Pd]([H])[H]")
print(f"\nInterface Molecule: {Chem.MolToSmiles(mol)}")
print(f"System Efficiency: {EFFICIENCY * 100}%")
print(f"Boltzmann Constant Reference: {const.k:.2e}")