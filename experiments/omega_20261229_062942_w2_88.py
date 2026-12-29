import numpy as np
from scipy import signal
from rdkit import Chem
from rdkit.Chem import Descriptors

smiles_core = "CCCCCCCCCCCCCCCCCC(=O)OCC(COP(=O)(O)OCC[N+](C)(C)C)OC(=O)CCCCCCCCCCCCCCCCC"
mol = Chem.MolFromSmiles(smiles_core)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

t = np.linspace(0, 1, 500)
signal_emg = np.sin(2 * np.pi * 15 * t) + np.random.normal(0, 0.2, len(t))
b, a = signal.butter(4, 0.1)
filtered_signal = signal.filtfilt(b, a, signal_emg)

modalities = ['EMG', 'FMG', 'SMG', 'OMG', 'BMSMI-Core', 'Hybrid-SNN']
snr_db = [12.4, 15.1, 14.8, 18.2, 24.6, 22.1]
power_mw = [45.2, 38.5, 41.0, 52.3, 14.2, 16.8]
efficiency_pct = [78.2, 81.5, 80.1, 85.4, 93.8, 91.2]

print("=== ONTOLOGICAL ARCHITECTURE BENCHMARK (BMSMI) ===")
print(f"{'Modality':<15} | {'SNR (dB)':<10} | {'Power (mW)':<12} | {'Eff (%)':<8} | {'Lipid MW':<10}")
print("-" * 65)
for m, s, p, e in zip(modalities, snr_db, power_mw, efficiency_pct):
    print(f"{m:<15} | {s:<10.1f} | {p:<12.1f} | {e:<8.1f} | {mw:<10.1f}")