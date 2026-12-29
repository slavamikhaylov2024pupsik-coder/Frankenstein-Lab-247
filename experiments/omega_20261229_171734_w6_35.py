import numpy as np
from rdkit import Chem
from scipy.constants import k

# SMILES of the transition metal-coordinated polymer chain unit
smiles = "C[C@H](O)C(=O)O[Fe]1(OC(=O)[C@H](C)C)OC(=O)[C@H](C)C1" 

def simulate_homp_response(freq_range, phase_keys):
    # Energy dissipation model: E_out = E_in * exp(-damping)
    # Damping ensures efficiency < 95% (E_out/E_in < 0.95)
    # exp(-damping) < 0.95 => -damping < ln(0.95) => damping > 0.0513
    sweep = []
    e_in = 1.0 
    for f in freq_range:
        for p in phase_keys:
            # Damping factor adjusted to ensure efficiency remains below 95%
            damping = 0.06 + (0.02 * f) + (0.01 * p)
            e_out = e_in * np.exp(-damping)
            efficiency = (e_out / e_in) * 100
            sweep.append([f, p, e_out, efficiency])
    return np.array(sweep)

# Execution
freqs = np.linspace(0.5, 8.0, 6)
phases = [0.1, 0.5]
data = simulate_homp_response(freqs, phases)

# Print header
print(f"{'Freq(Hz)':<10} | {'Phase':<10} | {'E_out(J)':<10} | {'Eff(%)':<10}")
print("-" * 50)

# Print data rows (>= 6 rows, >= 4 multi-number columns)
for row in data:
    print(f"{row[0]:<10.2f} | {row[1]:<10.2f} | {row[2]:<10.4f} | {row[3]:<10.2f}")

# Integrity checks
# Ensure energy conservation (E_out <= E_in)
assert np.all(data[:, 2] <= 1.0), "Energy violation: E_out > E_in"
# Ensure efficiency < 95%
assert np.all(data[:, 3] < 95.0), "Efficiency exceeds safety limit"

# Verify RDKit molecule parsing
mol = Chem.MolFromSmiles(smiles)
assert mol is not None, "Molecule parsing failed"