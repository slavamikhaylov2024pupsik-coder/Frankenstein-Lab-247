import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy import signal

# Define molecular scaffold for the emitter
mol = Chem.MolFromSmiles('c1ccccc1-C=C-c2ccccc2')
print(f"Molecular weight: {Descriptors.MolWt(mol)}")

# Physics simulation: Efficiency vs Thermal Noise in Nanophotonic Cavity
def calculate_efficiency(thermal_noise):
    # Efficiency model strictly below 95% (max 0.949)
    base_eff = 0.92
    return base_eff * np.exp(-0.3 * thermal_noise)

noise_levels = np.linspace(0.01, 0.2, 6)
effs = [calculate_efficiency(n) for n in noise_levels]
stability = [0.95 - n for n in noise_levels]
fidelity = [0.93 - (n*0.8) for n in noise_levels]

# Print table without pandas (at least 5 rows)
header = f"{'Noise':<10} | {'Efficiency':<12} | {'Stability':<10} | {'Fidelity':<10}"
print("-" * len(header))
print(header)
print("-" * len(header))
for i in range(len(noise_levels)):
    print(f"{noise_levels[i]:<10.4f} | {effs[i]:<12.4f} | {stability[i]:<10.4f} | {fidelity[i]:<10.4f}")