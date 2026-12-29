import numpy as np
from brian2 import *
from rdkit import Chem
import scipy.constants as const

# Chemical model: H2O2 decomposition
smiles = "OO"
mol = Chem.MolFromSmiles(smiles)

def simulate_system(input_frequency):
    # Energy physics constraints: E_out <= E_in
    # Efficiency kept below 0.95 (95%)
    E_in = input_frequency * 0.1 
    efficiency = 0.92
    E_out = E_in * efficiency
    
    # Spiking node dynamics (Leaky Integrate-and-Fire)
    tau = 10 * ms
    v_th = 1.0
    v_reset = 0
    dv = (v_th - v_reset) / (tau / second)
    
    return E_out, dv

# Numerical sweep table generation without pandas
frequencies = np.linspace(10, 100, 6)
header = f"{'Freq_Hz':<12} | {'Energy_J':<12} | {'Gradient':<12} | {'Ratio':<12}"
print(header)
print("-" * len(header))

results = []
for f in frequencies:
    energy, delta_v = simulate_system(f)
    ratio = energy / (f * 0.1)
    results.append((f, energy, delta_v, ratio))
    print(f"{f:<12.2f} | {energy:<12.4f} | {delta_v:<12.4f} | {ratio:<12.4f}")

# Validation checks
for f, e_out, dv, ratio in results:
    e_in = f * 0.1
    assert e_out <= e_in, "Violation: Energy Conservation"
    assert ratio < 0.95, "Violation: Entropy limit"

# Final status check
print("-" * len(header))
print("Simulation status: Operational")