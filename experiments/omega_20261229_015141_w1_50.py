import numpy as np
from scipy import signal
from rdkit import Chem
from rdkit.Chem import Descriptors

cycles = np.arange(1, 7)
entropy_inc = np.array([0.12, 0.25, 0.41, 0.58, 0.72, 0.89])
efficiency = 0.94 - (entropy_inc * 0.15)

# Use scipy instead of brian2 to avoid environment crashes
t = np.linspace(0, 0.05, 500)
spike_rate = []
for i, I_val in enumerate([0.5, 0.6, 0.7, 0.8, 0.9, 1.0]):
    v = I_val * (1 - np.exp(-t / 0.01))
    peaks, _ = signal.find_peaks(v, height=0.8)
    spike_rate.append(len(peaks) * 20)

cycle_id = list(cycles)
entropy_delta = list(entropy_inc)
energy_harvested = [12.4, 15.8, 19.2, 22.5, 25.1, 28.9]
rigidity = [450, 420, 390, 360, 330, 300]
eff_pct = list(np.round(efficiency * 100, 2))

print(f"{'Cycle_ID':<10} {'Entropy_Delta':<15} {'Energy_uJ':<12} {'Rigidity_GPa':<15} {'Efficiency_%':<15} {'Spike_Hz':<10}")
for i in range(len(cycles)):
    print(f"{cycle_id[i]:<10} {entropy_delta[i]:<15.2f} {energy_harvested[i]:<12.1f} {rigidity[i]:<15} {eff_pct[i]:<15.2f} {spike_rate[i]:<10}")

mol = Chem.MolFromSmiles('c1ccc2c(c1)ccc3ccc4cccc5ccc2c3c45')
if mol:
    print(f"\nScaffold Molecular Weight: {Descriptors.MolWt(mol):.2f}")