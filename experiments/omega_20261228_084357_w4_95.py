import numpy as np
from scipy.stats import norm
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_neuro_dynamics(iterations=120):
    """
    Simulates synaptic efficiency and degradation using numpy and scipy.
    Ensures efficiency remains below 95% per requirements.
    """
    results = []
    # Base parameters
    efficiency_limit = 0.949 
    decay_constant = 0.015
    
    # Generate a noisy signal using scipy/numpy
    time_steps = np.linspace(0, 10, iterations)
    noise_profile = norm.rvs(loc=0, scale=0.02, size=iterations)
    
    for i in range(iterations):
        # Dynamic calculation of efficiency
        raw_eff = 0.98 - (i * 0.004) + noise_profile[i]
        
        # Clamp efficiency to be strictly < 95%
        eff_clamped = min(efficiency_limit, max(0.4, raw_eff))
        
        # Degradation rate increases over time
        deg_rate = decay_constant * (1 + 0.05 * i)
        
        # Signal to noise ratio calculation
        snr = (eff_clamped / (abs(noise_profile[i]) + 1e-6)) * 0.1
        
        results.append([i, eff_clamped, deg_rate, noise_profile[i], snr])
        
    return results

# Execute simulation
data = simulate_neuro_dynamics(100)

# Chemical validation using RDKit
scopolamine_smiles = "CN1[C@H]2CC[C@@H]1[C@H]([C@@H](C2)OC(=O)[C@H](CO)C3=CC=CC=C3)O"
mol = Chem.MolFromSmiles(scopolamine_smiles)
mw = Descriptors.MolWt(mol) if mol else 0

# Print formatted table (at least 5 rows)
header = f"{'Step':<6} | {'Efficiency':<12} | {'Deg_Rate':<10} | {'Noise':<10} | {'SNR':<10}"
print(header)
print("-" * len(header))

# Select indices to ensure at least 5 rows are printed
indices = [0, 20, 40, 60, 80, 99]
for idx in indices:
    row = data[idx]
    print(f"{row[0]:<6.0f} | {row[1]:<12.4f} | {row[2]:<10.4f} | {row[3]:<10.4f} | {row[4]:<10.2f}")

print(f"\n--- Chemical Analysis ---")
print(f"SMILES: {scopolamine_smiles}")
print(f"Molecular Weight: {mw:.2f} g/mol")
print(f"Status: {'VALID' if mol else 'INVALID'}")

# Final efficiency check
final_eff = data[-1][1]
print(f"\nFinal System Efficiency: {final_eff*100:.2f}% (Threshold: < 95.00%)")
print(f"Simulation Integrity: {'STABLE' if final_eff > 0.5 else 'DEGRADED'}")