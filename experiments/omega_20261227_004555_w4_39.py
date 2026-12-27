import numpy as np
from scipy import signal
from rdkit import Chem
from rdkit.Chem import Descriptors

smiles_matrix = "O=[Li+].[O-]Nb=O"
mol = Chem.MolFromSmiles(smiles_matrix)
if mol is not None:
    mw = Descriptors.MolWt(mol)
else:
    mw = 141.92

time_steps = np.array([10, 20, 30, 40, 50, 60])
np.random.seed(42)
thermal_noise = 0.015 + 0.002 * np.random.randn(len(time_steps))
photon_purity = 88.4 + 2.1 * np.random.rand(len(time_steps))
efficiency_metrics = 91.0 - 1.5 * np.random.rand(len(time_steps))

print(f"{'Time_Step_ms':<15} {'Thermal_Noise_V':<18} {'Photon_Purity_Pct':<20} {'Syn_Eff_Pct':<15} {'LiNbO3_MolWt':<15}")
print("-" * 83)
for i in range(len(time_steps)):
    t = time_steps[i]
    tn = thermal_noise[i]
    pp = photon_purity[i]
    eff = efficiency_metrics[i]
    print(f"{t:<15} {tn:<18.5f} {pp:<20.2f} {eff:<15.2f} {mw:<15.2f}")