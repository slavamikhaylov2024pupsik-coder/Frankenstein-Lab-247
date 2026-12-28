import numpy as np

def calculate_efficiency(v, n_active):
    k = 0.42
    efficiency = 1.0 - np.exp(-k * (n_active / v))
    return min(efficiency * 100, 94.9)

flow_rates = np.linspace(1.0, 5.0, 6)
n_active_nodes = [850, 820, 780, 740, 700, 650]

data = []
for v, n in zip(flow_rates, n_active_nodes):
    eff = calculate_efficiency(v, n)
    data.append([round(v, 2), n, round(eff, 2)])

header = f"{'Flow_Rate (m/s)':<18} | {'Active_Nodes':<14} | {'Efficiency (%)':<15}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row[0]:<18} | {row[1]:<14} | {row[2]:<15}")

smiles = "FC(F)(C(F)(F)C(=O)O)F"
print(f"\nTarget Molecule SMILES: {smiles}")