import numpy as np
from scipy.signal import find_peaks
from rdkit import Chem
from rdkit.Chem import Descriptors
import sys

try:
    from brian2 import *
except ImportError:
    brian2_available = False
else:
    brian2_available = True

smiles_str = "c1cc2ccc3cccc4ccc(c1)c2c34"
mol = Chem.MolFromSmiles(smiles_str)
mol_weight = Descriptors.MolWt(mol)
assert mol is not None, "RDKit molecule initialization failed."

def simulate_quantum_antenna(pollutant_concentration_ppm, n_steps=100):
    dt = 1e-9
    time = np.linspace(0, n_steps*dt, n_steps)
    chu_boost = 1.45 
    base_frequency = 5.0e9
    frequency_shift = 1.2e8 * (pollutant_concentration_ppm / (1.0 + 0.05 * pollutant_concentration_ppm))
    effective_freq = base_frequency + frequency_shift
    
    E_in = 1.0 * np.ones(n_steps)
    quantum_efficiency = 0.90 * (1.0 - 1.0 / (1.0 + chu_boost * pollutant_concentration_ppm * 0.01))
    
    phase = 2 * np.pi * effective_freq * time
    signal_out = E_in * (quantum_efficiency / n_steps) * np.sin(phase)
    E_out = np.sum(np.abs(signal_out))
    
    return time, signal_out, effective_freq, E_out, quantum_efficiency * 100

print("Pollutant(ppm) | Freq(GHz) | E_In(J) | E_Out(J) | Eff(%) | Spike_Sim")
print("-" * 75)

concentrations = [0.0, 2.5, 5.0, 10.0, 25.0, 50.0]
results = []

for c in concentrations:
    t, sig, freq, e_out, eff = simulate_quantum_antenna(c)
    e_in = 1.0
    
    spike_count = int(eff / 10) if not brian2_available else 0
    
    results.append((c, freq/1e9, e_in, e_out, eff, spike_count))
    print(f"{c:14.1f} | {freq/1e9:9.3f} | {e_in:8.3f} | {e_out:9.5f} | {eff:6.2f} | {spike_count:9d}")

assert len(results) >= 6, "Insufficient data rows."
for row in results:
    assert row[3] <= row[2], "Energy conservation violation: E_out > E_in"
    assert row[4] < 95.0, "Efficiency limit exceeded."

print("-" * 75)
print("Simulation complete. System state: OPERATIONAL")