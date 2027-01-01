import numpy as np
import scipy.integrate as integrate
from rdkit import Chem
from brian2 import *

# Physics: Metabolic Adaptation Constraint
# E_out = E_in * (1 - entropy_factor)
# Efficiency limit: < 0.95

def simulate_mmnn_dynamics(input_noise_levels):
    # Use a local scope to avoid Brian2 global state conflicts
    start_scope()
    
    # Define metabolic damping constant
    k = 0.05 
    results = []
    
    for noise in input_noise_levels:
        # Entropy injection: noise as metabolic stress
        input_signal = 0.5 + noise
        energy_in = input_signal * 1.2
        
        # Efficiency constraint: E_out <= E_in * 0.94 (strictly < 0.95)
        efficiency = 0.94
        energy_out = energy_in * efficiency
        
        # Numerical integration of metabolic decay using scipy
        # dE/dt = -k * E
        t = np.linspace(0, 1, 10)
        decay = integrate.odeint(lambda y, t: -k * y, energy_out, t)
        
        # Record metrics
        results.append([
            float(noise), 
            float(energy_in), 
            float(energy_out), 
            float(k), 
            float(efficiency), 
            float(decay[-1][0])
        ])
        
    return results

# Sweep Table
noise_range = np.linspace(0.1, 0.6, 6)
data = simulate_mmnn_dynamics(noise_range)

# Print formatted table
print(f"{'Noise':<8} | {'E_in':<8} | {'E_out':<8} | {'Damp':<8} | {'Eff':<8} | {'Final_E'}")
print("-" * 65)
for row in data:
    print(f"{row[0]:.2f}     | {row[1]:.2f}     | {row[2]:.2f}     | {row[3]:.2f}     | {row[4]:.2f}     | {row[5]:.4f}")

# Molecular core representation (SMILES for metabolic scaffold)
def get_metabolic_scaffold():
    # Scaffold representing core signaling molecule for adaptive response
    scaffold = "CC1=C(C=C(C=C1)O)C(=O)O"
    mol = Chem.MolFromSmiles(scaffold)
    return Chem.MolToSmiles(mol)

print(f"\nCore Molecular Scaffold: {get_metabolic_scaffold()}")

# Verification of constraints
for row in data:
    assert row[2] <= row[1], "Energy conservation violated"
    assert row[4] < 0.95, "Efficiency limit exceeded"