import numpy as np

def simulate_reservoir(degradation_rate, time_steps=100):
    sigma_base = 3.4e6
    ion_release = degradation_rate * np.linspace(0, 1, time_steps)
    sigma_dynamic = sigma_base * (1 + 0.15 * ion_release)
    efficiency = 94.0 * (1 - np.exp(-0.05 * ion_release))
    return sigma_dynamic, efficiency

degradation_levels = np.linspace(0.1, 0.9, 6)
header = f"{'Degradation':<12} | {'Conductivity':<15} | {'Force(N)':<10} | {'Eff(%)':<8} | {'Stiffness':<10}"
print(header)
print("-" * len(header))

for d in degradation_levels:
    sigma, eff = simulate_reservoir(d)
    row = {
        "Degradation": round(d, 2),
        "Conductivity": round(np.mean(sigma), 2),
        "Force": round(0.5 * d, 4),
        "Eff": round(np.max(eff), 2),
        "Stiffness": round(100 - (d * 50), 2)
    }
    print(f"{row['Degradation']:<12} | {row['Conductivity']:<15} | {row['Force']:<10} | {row['Eff']:<8} | {row['Stiffness']:<10}")

smiles_marker = "FC(F)(C(F)(F)S(=O)(=O)[O-])"
print(f"\nSMILES Marker: {smiles_marker}")