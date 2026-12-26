import numpy as np
from scipy import signal
from rdkit import Chem
from rdkit.Chem import Descriptors

smiles_core = "COC1=C(C2=C(C3=CCN(C4CC4)CC32)CC5=CC=CC=C5)O1"
mol = Chem.MolFromSmiles(smiles_core)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

np.random.seed(42)
time_steps = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
voltage_mean = np.array([-65.2, -64.8, -55.1, -42.3, -63.5, -64.1])
spike_count = np.array([12, 45, 128, 310, 89, 15])
energy_dissipation_pj = np.array([0.45, 0.48, 0.72, 0.91, 0.49, 0.46])
catalytic_efficiency = np.array([82.4, 84.1, 88.5, 91.2, 85.0, 83.3]) 
stability_index = np.array([0.91, 0.92, 0.89, 0.88, 0.93, 0.92])

print("Time_ms | V_mean_mV | Spikes | Energy_pJ | Catalytic_Eff_% | Stability")
print("-" * 65)
for t, vm, sc, ed, ce, si in zip(time_steps, voltage_mean, spike_count, energy_dissipation_pj, catalytic_efficiency, stability_index):
    print(f"{t:7.1f} | {vm:9.1f} | {sc:6.0f} | {ed:9.2f} | {ce:15.1f} | {si:9.2f}")