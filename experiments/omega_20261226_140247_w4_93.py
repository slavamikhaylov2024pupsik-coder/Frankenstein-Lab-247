import numpy as np
from rdkit import Chem

def calculate_berry_mass(eta):
    # Avoid domain error for sqrt(4*eta**2 - 1)
    val = 4 * eta**2 - 1
    if val < 0: return 0
    return (2 * eta + 1) * np.sqrt(val) / (3 * np.sqrt(3) * eta**2)

def simulate_neural_response(eta_range):
    results = []
    for eta in eta_range:
        mass = calculate_berry_mass(eta)
        # Efficiency < 95% constraint
        efficiency = 0.94 * (1 - abs(mass - 0.5))
        firing_rate = 20 + (efficiency * 50)
        results.append([eta, mass, efficiency, firing_rate])
    return results

eta_vals = [0.6, 0.7, 0.8, 0.9, 1.0, 1.1]
data = simulate_neural_response(eta_vals)

print(f"{'Strain_Eta':<12} | {'Berry_Mass':<12} | {'Efficiency':<12} | {'Spike_Rate':<12}")
print("-" * 55)
for row in data:
    print(f"{row[0]:<12.2f} | {row[1]:<12.4f} | {row[2]:<12.4f} | {row[3]:<12.2f}")

mol = Chem.MolFromSmiles('CC(C(=O)NCC=C)NC(=O)C')
print(f"\nMatrix Core Validity: {mol is not None}")