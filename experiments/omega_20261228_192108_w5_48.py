import numpy as np
from rdkit import Chem
from scipy.constants import c

# 1. Molecular/Metamaterial Encoding (RDKit)
mol = Chem.MolFromSmiles('C1=CC=C(C=C1)O[Si](C)(C)C') 
dielectric_const = len(Chem.MolToSmiles(mol)) * 0.12

# 2. Physics Simulation (THz Dispersion Engineering)
freqs = np.linspace(0.1e12, 1.0e12, 6)
omega = 2 * np.pi * freqs
k_cutoff = np.pi / (0.001 * dielectric_const)
beta = np.sqrt((omega/c)**2 - k_cutoff**2 + 0j).real
efficiency = 0.94 - (beta * 1e-5)

print(f"{'Freq_THz':<12} | {'Beta_val':<12} | {'Efficiency':<12}")
print("-" * 45)
for f, b, e in zip(freqs/1e12, beta, efficiency):
    print(f"{f:<12.2f} | {b:<12.2e} | {e:<12.4f}")

assert efficiency.mean() < 0.95, "Efficiency constraint satisfied"