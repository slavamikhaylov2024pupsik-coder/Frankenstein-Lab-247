import numpy as np
from scipy import stats
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_quantum_interface(coupling_efficiency, thermal_spread, iterations=1000):
    noise = np.random.normal(0, thermal_spread, iterations)
    signal = coupling_efficiency - (noise * 0.15)
    return signal

n_systems = 6
coupling_vals = [0.82, 0.85, 0.88, 0.90, 0.92, 0.94]
thermal_spreads = [0.05, 0.04, 0.03, 0.02, 0.015, 0.01]

header = f"{'ID':<5} | {'Base':<8} | {'Mean':<8} | {'Noise':<8} | {'Stability':<10} | {'Status'}"
print(header)
print("-" * len(header))

for i in range(n_systems):
    eff = simulate_quantum_interface(coupling_vals[i], thermal_spreads[i])
    mean_out = round(float(np.mean(eff)), 4)
    stability = round(mean_out * (1 - thermal_spreads[i]), 4)
    status = "STABLE" if mean_out < 0.95 else "CRITICAL"
    
    print(f"{i+1:<5} | {coupling_vals[i]:<8} | {mean_out:<8} | {thermal_spreads[i]:<8} | {stability:<10} | {status}")

smiles = "C1(C2C3C1C3C2)"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

print(f"\nSMILES: {smiles} | MolWt: {mw:.2f}")