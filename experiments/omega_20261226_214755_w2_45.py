import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors

b2.prefs.codegen.target = 'numpy'
b2.seed(42)

def run_neuro_sim():
    tau = 20 * b2.ms
    eqs = 'dv/dt = (1 - v) / tau : 1'
    G = b2.NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0', method='exact')
    G.v = 'rand()'
    M = b2.SpikeMonitor(G)
    b2.run(50 * b2.ms)
    return np.mean(M.count)

def efficiency_calc(n_sensors, current_noise):
    eff = 1.0 - (current_noise * 0.05) / n_sensors
    return min(eff, 0.949)

smiles = "C1=CC=C(C=C1)C(=O)O"
mol = Chem.MolFromSmiles(smiles)

n_sensors = [8, 16, 32, 64, 128, 256]
results = [[n, efficiency_calc(n, 0.2), efficiency_calc(n, 0.2) * 100] for n in n_sensors]

print(f"{'Sensors':<10} | {'Efficiency_Factor':<18} | {'Efficiency_%':<12}")
print("-" * 45)
for row in results:
    print(f"{row[0]:<10} | {row[1]:.4f}{'':<12} | {row[2]:.2f}")

if mol:
    print(f"\nMolecular Weight: {Descriptors.MolWt(mol):.2f}")
    print(f"Spike Rate Mean: {run_neuro_sim():.2f}")