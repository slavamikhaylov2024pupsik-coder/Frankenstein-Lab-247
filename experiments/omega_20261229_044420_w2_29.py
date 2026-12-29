import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.signal import butter, lfilter

smiles_core = "CN1CCC[C@H]1c2cccnc2"
mol = Chem.MolFromSmiles(smiles_core)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

time_steps = np.linspace(0, 10, 10)
current_base = np.exp(-0.1 * time_steps) * 50.0
noise = np.random.normal(0, 1.5, len(time_steps))
measured_current = current_base + noise

b, a = butter(1, 0.2)
filtered_current = lfilter(b, a, measured_current)

print("| Step | MW (g/mol) | LogP | Spike Count | Current (uA) | Efficiency (%) |")
print("|---|---|---|---|---|---|")
for i in range(len(time_steps)):
    eff = float(np.clip(85.0 - i * 1.2 + noise[i]*0.1, 40.0, 94.5))
    spikes = int(i * 3 % 7)
    cur = float(filtered_current[i])
    print(f"| {i+1} | {mw:.2f} | {logp:.2f} | {spikes} | {cur:.2f} | {eff:.2f} |")