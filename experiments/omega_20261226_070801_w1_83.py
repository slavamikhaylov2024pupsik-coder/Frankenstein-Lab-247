import numpy as np
from rdkit import Chem

def calculate_efficiency(temp, defect_density):
    base_k = 0.94
    loss = (defect_density * 1e-12) + (temp * 0.0001)
    return max(0.80, min(0.94, base_k - loss))

mol = Chem.MolFromSmiles('O=[Si](O)O.C#N')

data = []
temps = [300, 320, 340, 360, 380, 400]
defect_densities = [500, 600, 700, 800, 900, 1000]

print(f"{'Temp(K)':<10} | {'Defects':<10} | {'Efficiency':<10} | {'Spike_Rate(Hz)':<15}")
print("-" * 55)

for t, d in zip(temps, defect_densities):
    eff = calculate_efficiency(t, d)
    spike_rate = 100 * eff * np.random.uniform(0.9, 1.0)
    data.append([t, d, eff, spike_rate])
    print(f"{t:<10} | {d:<10} | {eff:.4f}     | {spike_rate:.2f}")

v_bias = 3.3
r_eff = 1e6
power_draw = (v_bias**2) / r_eff
print(f"\nOperational Power Draw: {power_draw * 1e6:.2f} uW")