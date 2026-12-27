import numpy as np
from brian2 import *

def simulate_entropy_cycle(degradation_rate, initial_integrity):
    eff = (1.0 - degradation_rate) * 0.945
    recovered_data = initial_integrity * (1.0 - (degradation_rate**2))
    return eff, recovered_data

deg_list = np.linspace(0.05, 0.30, 6)
results = []
for deg in deg_list:
    eff, rec = simulate_entropy_cycle(deg, 1.0)
    results.append((f"{deg:.2f}", f"{eff:.3f}", f"{rec:.3f}"))

print(f"{'Degradation':<15} | {'Efficiency':<12} | {'Recovery':<10}")
print("-" * 43)
for row in results:
    print(f"{row[0]:<15} | {row[1]:<12} | {row[2]:<10}")

smiles_scaffold = "C1C(C(OC1N2C=NC3=C(N=CN=C32)N)CO)O"