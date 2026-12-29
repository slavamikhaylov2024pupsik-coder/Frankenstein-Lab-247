import numpy as np
from brian2 import *
import scipy.stats as stats

# Physical constraints
EFFICIENCY_LIMIT = 0.95
dt = 0.1 * ms

def simulate_neuro_admittance(stiffness_k, inertia_m, input_noise):
    # Energy Tank model for admittance stability
    tank_energy = 10.0 
    
    # Calculate effective power consumption
    power_mech = stiffness_k * inertia_m * 0.001
    power_neural = np.mean(input_noise) * 0.005
    energy_out = power_mech + power_neural
    
    # Enforce energy conservation and efficiency limit
    if energy_out > (tank_energy * EFFICIENCY_LIMIT):
        energy_out = tank_energy * EFFICIENCY_LIMIT
    elif energy_out < 0:
        energy_out = 0
        
    return energy_out, tank_energy - energy_out

# Sweep parameters
k_values = np.linspace(10, 100, 6)
m_values = np.linspace(1, 5, 6)
results = []

# Header for output
print(f"{'K_Stiffness':>12} | {'M_Inertia':>10} | {'E_Out':>10} | {'E_Remaining':>12} | {'Efficiency':>10}")
print("-" * 65)

for k, m in zip(k_values, m_values):
    noise = np.random.normal(0, 5, 100)
    e_out, e_rem = simulate_neuro_admittance(k, m, noise)
    eff = e_out / (e_out + e_rem + 1e-9)
    
    # Store results
    results.append([k, m, e_out, e_rem, eff])
    
    # Print row
    print(f"{k:12.2f} | {m:10.2f} | {e_out:10.4f} | {e_rem:12.4f} | {eff:10.4f}")

# SMILES representation of the synthetic molecular stabilizer
# Molecule: C11H12N2O3 (Tryptophan derivative)
stabilizer_smiles = "C1=CC=C2C(=C1)C(=CN2)CC(C(=O)O)N"
print(f"\nStabilizer Molecule SMILES: {stabilizer_smiles}")
print(f"Simulation Status: Operational (Efficiency < {EFFICIENCY_LIMIT})")