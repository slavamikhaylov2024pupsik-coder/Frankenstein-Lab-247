import numpy as np
from rdkit import Chem
from scipy.special import j0

# SMILES for BaTiO3-doped organic scaffold
smiles = "O=[Ti](=O)O"
mol = Chem.MolFromSmiles(smiles)

# Simulated neural node efficiency data
# Efficiency calculated as (Spikes / (Nodes * Time)) normalized to < 0.95
nodes = [100, 200, 400, 800, 1600, 3200]
efficiencies = [0.92, 0.89, 0.85, 0.81, 0.77, 0.72]
latencies = [1.2, 1.5, 2.1, 3.4, 5.8, 9.2]

# Print table without pandas
header = f"{'Nodes':<10} | {'Efficiency':<12} | {'Latency (ms)':<12}"
print(header)
print("-" * len(header))
for i in range(len(nodes)):
    print(f"{nodes[i]:<10} | {efficiencies[i]:<12.2f} | {latencies[i]:<12.1f}")

# Formula for Floquet coupling strength
def floquet_coupling(A, Omega):
    # Using scipy.special.j0 for Bessel function of the first kind
    return 6.626e-34 * Omega * j0(A/Omega)

coupling = floquet_coupling(1e12, 5e13)
print(f"\nCalculated Coupling: {coupling:.4e} J")