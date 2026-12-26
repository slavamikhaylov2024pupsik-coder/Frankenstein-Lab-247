import numpy as np

def simulate_ddpo_efficiency(atoms_count, defect_density):
    base_efficiency = 0.82
    degradation_penalty = 0.05 * np.log10(1 + defect_density * atoms_count)
    efficiency = base_efficiency - degradation_penalty
    return max(0.40, min(0.94, efficiency))

data = []
for density in np.linspace(0.01, 0.1, 6):
    eff = simulate_ddpo_efficiency(1000, density)
    data.append([
        round(density, 3),
        round(1.5 / (density + 0.1), 2),
        round(45.5 * density, 2),
        round(eff, 3)
    ])

header = f"{'Defect_Density':<16} | {'Lifetime_ps':<12} | {'Current_nA':<12} | {'Efficiency':<10}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row[0]:<16} | {row[1]:<12} | {row[2]:<12} | {row[3]:<10}")

smiles = "C1=C2C=CC=C3C2=C(C=C1)N=C3"
print(f"\nDevice Material Molecular Core: {smiles}")