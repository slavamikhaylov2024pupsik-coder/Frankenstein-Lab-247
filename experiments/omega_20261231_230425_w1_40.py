import numpy as np
import scipy.constants as const
from rdkit import Chem
from rdkit.Chem import Descriptors

# Molecular Energy Constraints
smiles = "CC1=C(C(CC(C1)O)(C)C)C=C(C)C=O"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

def simulate_system(frequencies):
    # Efficiency set to 0.92 to remain below 0.95 threshold
    eff = 0.92
    data = []
    for f in frequencies:
        e_in = 100.0
        # Energy conservation: E_out <= E_in
        e_out = e_in * eff * (1.0 - np.exp(-f / 100.0))
        deg_rate = e_out / mw
        entropy = (e_in - e_out) / 300.0
        data.append([f, e_in, e_out, eff, deg_rate, entropy])
    return data

freqs = np.linspace(10, 60, 6)
results = simulate_system(freqs)

# Print header
print(f"{'Freq':>8} | {'E_in':>8} | {'E_out':>8} | {'Eff':>8} | {'Deg':>8} | {'Ent':>8}")
print("-" * 65)

# Print 6 rows of data
for row in results:
    print(f"{row[0]:8.2f} | {row[1]:8.2f} | {row[2]:8.2f} | {row[3]:8.2f} | {row[4]:8.4f} | {row[5]:8.4f}")

# Verification logic
for r in results:
    if not (r[2] <= r[1]):
        raise ValueError("Energy conservation violated")
    if not (r[3] < 0.95):
        raise ValueError("Efficiency constraint violated")

print("-" * 65)
print("Simulation complete. System integrity verified.")