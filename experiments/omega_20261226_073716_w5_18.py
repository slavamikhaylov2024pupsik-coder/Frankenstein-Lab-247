import numpy as np
from scipy.stats import norm

def simulate_degradation_cycle(steps=10):
    data = []
    v = 0.5
    for i in range(steps):
        # Simulate degradation noise
        degradation = np.random.normal(0, 0.01)
        # Efficiency constraint < 95% (0.94)
        v = (v + degradation) * 0.94 
        efficiency = 0.94 - abs(degradation)
        data.append([i, round(v, 4), round(degradation, 4), round(efficiency, 4)])
    return data

results = simulate_degradation_cycle(6)

header = f"{'Step':<6} | {'Potential':<10} | {'Entropy':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))
for row in results:
    print(f"{row[0]:<6} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10}")

smiles = "C1=CC=C(C=C1)CC(C2=CC=CC=C2)N(C)C" 
print(f"\nStabilization Molecule SMILES: {smiles}")