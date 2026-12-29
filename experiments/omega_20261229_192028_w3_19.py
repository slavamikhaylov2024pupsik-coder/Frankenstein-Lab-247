import numpy as np
import scipy.stats as stats
from rdkit import Chem
from rdkit.Chem import Descriptors

# Molecular Analysis
smiles = "CC(=O)OCC[N+](C)(C)C"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

# Simulation Parameters
# Efficiency < 0.95, Energy Out <= Energy In
efficiency = 0.92
iterations = 6
results = []

# Simulation Loop
for i in range(iterations):
    e_in = 100.0 + (i * 25.0)
    e_out = e_in * efficiency
    
    # Simulate spike activity based on energy input
    # Using Poisson distribution to model neural firing
    spike_count = np.random.poisson(lam=(e_out / 5.0))
    
    results.append([e_in, e_out, float(spike_count), float(mw)])

# Header for the table
header = f"{'E_in':<10} | {'E_out':<10} | {'Spikes':<10} | {'Mol_MW':<10}"
separator = "-" * len(header)

print("Scientific Simulation Results:")
print(separator)
print(header)
print(separator)

# Print 6 rows of data
for row in results:
    print(f"{row[0]:<10.1f} | {row[1]:<10.1f} | {row[2]:<10.1f} | {row[3]:<10.2f}")

# Validation Logic
for r in results:
    e_in, e_out, _, _ = r
    # Energy conservation check
    if e_out > e_in:
        raise ValueError("Energy conservation violated")
    # Efficiency check
    if (e_out / e_in) >= 0.95:
        raise ValueError("Efficiency limit exceeded")

print(separator)
print("Simulation complete. Constraints verified.")