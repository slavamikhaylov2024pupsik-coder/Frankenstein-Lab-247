import numpy as np
from scipy.integrate import odeint

def calculate_kpt_efficiency(freq, amplitude, coupling):
    loss = (0.02 * freq) + (0.01 / (amplitude + 1e-6)) + (0.05 * coupling)
    return 1.0 - loss

freqs = np.linspace(0.05, 8.0, 6)
amps = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
couplings = np.array([0.05, 0.08, 0.12, 0.15, 0.18, 0.22])

header = f"{'Freq(Hz)':<12} | {'Amp(V)':<8} | {'Coupling':<10} | {'Eff':<8} | {'Stability':<12}"
print(header)
print("-" * len(header))

for i in range(6):
    eff = calculate_kpt_efficiency(freqs[i], amps[i], couplings[i])
    stability = "Stable" if eff > 0.8 else "Metastable"
    print(f"{round(freqs[i], 3):<12} | {amps[i]:<8} | {couplings[i]:<10} | {round(eff, 4):<8} | {stability:<12}")

smiles_matrix = "C1=CC=C(C=C1)O[Si](O)(O)O"
print(f"\nConstructed Polymer Interface SMILES: {smiles_matrix}")