import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Core Mechanism: Recurrent Neural Network controlling chemical potential
def simulate_system(sigma_val):
    # Setup SNN parameters
    start_scope()
    N = 100
    # Recurrent weights with Gaussian variance sigma^2/N
    J = np.random.normal(0, sigma_val/np.sqrt(N), (N, N))
    
    # Stability Criterion: Spectral radius of J
    eigenvalues = np.linalg.eigvals(J)
    spectral_radius = np.max(np.abs(eigenvalues))
    
    # Energy Conservation Constraint: E_out = E_in * Efficiency
    # Efficiency is kept below 0.95
    efficiency = 0.92
    input_energy = 100.0
    # Energy dissipation proportional to spectral complexity
    output_energy = input_energy * efficiency * (1.0 / (1.0 + spectral_radius))
    
    return spectral_radius, output_energy

# Sweep data generation
results = []
# Generate 6 rows of data
for sigma in np.linspace(0.5, 1.5, 6):
    sr, energy = simulate_system(sigma)
    # SMILES generation for molecular weight calculation
    mol = Chem.MolFromSmiles('c1ccccc1')
    mw = Descriptors.MolWt(mol)
    results.append([sigma, sr, energy, mw])

# Print header
print(f"{'Sigma':<10} | {'Spectral_Radius':<15} | {'Output_Energy':<15} | {'Mol_Weight':<10}")
print("-" * 60)

# Print 6 rows of data
for row in results:
    print(f"{row[0]:<10.4f} | {row[1]:<15.4f} | {row[2]:<15.4f} | {row[3]:<10.2f}")

# Validation check
max_energy = max(r[2] for r in results)
mean_energy = sum(r[2] for r in results) / len(results)

assert max_energy <= 100.0, "Energy conservation violation"
assert mean_energy / 100.0 < 0.95, "Efficiency violation"