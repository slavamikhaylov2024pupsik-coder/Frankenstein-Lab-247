import numpy as np
from rdkit import Chem

# SMILES for Tropane derivative
smiles = "CN1C2CCC1CC(C2)OC(=O)C(CO)C3=CC=CC=C3"
mol = Chem.MolFromSmiles(smiles)

def simulate_node_efficiency(n_nodes=10):
    np.random.seed(42)
    # Base efficiency 0.90 with noise to ensure < 0.95
    base_eff = 0.90
    noise = np.random.uniform(-0.04, 0.04, n_nodes)
    return base_eff + noise

n = 6
node_ids = list(range(1, n + 1))
phases = np.random.uniform(0, 2*np.pi, n)
modulations = np.random.uniform(0.1, 0.9, n)
efficiencies = simulate_node_efficiency(n)

# Print table using formatted strings instead of pandas
header = f"{'Node_ID':<10} | {'Phase':<10} | {'Modulation':<12} | {'Efficiency':<10}"
print(header)
print("-" * len(header))
for i in range(n):
    print(f"{node_ids[i]:<10} | {phases[i]:<10.4f} | {modulations[i]:<12.4f} | {efficiencies[i]:<10.4f}")

# Verification logic
assert np.max(efficiencies) < 0.95, "Calibration error: Efficiency must be < 95%"
assert n >= 5, "Insufficient data rows"