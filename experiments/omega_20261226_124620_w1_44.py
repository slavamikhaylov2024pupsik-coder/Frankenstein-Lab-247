import numpy as np
from rdkit import Chem
from scipy.optimize import minimize

# 1. Molecular representation of the bioremediation catalyst (biomimetic peptide)
smiles = "CC(C)CC(NC(=O)C(CC1=CC=CC=C1)NC(=O)C(CC(C)C)N)C(=O)NCC(=O)O"
mol = Chem.MolFromSmiles(smiles)

# Simulation of 6 sensors detecting drift vs remediation efficiency (< 95% efficiency constraint)
def simulate_system():
    data = []
    # Metrics: Sensor ID, Drift (%), Remediation (%), Efficiency (%), Latency (ms), SNR (dB)
    for i in range(6):
        drift = np.random.uniform(10, 40)
        remediation = 94.2 - (i * 0.5)
        raw_efficiency = remediation - (drift * 0.1)
        # Ensure efficiency strictly stays below 95% per prompt instructions
        efficiency = min(94.9, raw_efficiency)
        latency = 12.5 + (i * 1.2)
        snr = 22.0 + (i * 0.8)
        data.append([i+1, round(drift,2), round(remediation,2), round(efficiency,2), round(latency,2), round(snr,2)])
    return data

results = simulate_system()

print(f"{'ID':<5} | {'Drift(%)':<10} | {'Remed(%)':<10} | {'Eff(%)':<10} | {'Lat(ms)':<10} | {'SNR(dB)':<10}")
print("-" * 70)
for row in results:
    print(f"{row[0]:<5} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10} | {row[4]:<10} | {row[5]:<10}")