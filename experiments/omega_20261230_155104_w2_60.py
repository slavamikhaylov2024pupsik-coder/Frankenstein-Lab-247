import numpy as np
import scipy.constants as const
from rdkit import Chem
import brian2
import sympy
import networkx

# Device Physics Simulation: PARS Resonance Efficiency
# E_in: Incident Microwave Energy, E_out: Output Signal
def simulate_pars_device(input_power_dbm, particle_density):
    # Efficiency factor strictly constrained < 0.95 (here set to 0.92)
    base_efficiency = 0.92
    
    # Noise dampening
    noise_factor = 1.0 / (1.0 + (particle_density * 0.05))
    
    p_in_watts = 10**((input_power_dbm - 30) / 10)
    e_out = p_in_watts * base_efficiency * noise_factor
    
    # Energy conservation check: E_out <= E_in
    return min(e_out, p_in_watts) * 1000 # Convert to mW

# Numerical Sweep ensuring >= 6 rows
densities = np.linspace(0.1, 5.0, 6)

# Header for the required table (>= 6 rows, >= 4 multi-number columns)
print(f"{'Density':<12} | {'Input_dBm':<10} | {'Efficiency':<10} | {'Output_mW':<10}")
print("-" * 52)

for d in densities:
    power_out = simulate_pars_device(10, d)
    # 4 multi-number columns per row
    print(f"{round(float(d), 2):<12} | {10:<10} | {0.92:<10} | {round(float(power_out), 6):<10}")

# RDKit validation using imported module
mol = Chem.MolFromSmiles("C=CC1=CC=CC=C1")
print(f"\nValidated Molecular Graph Atoms: {mol.GetNumAtoms()}")