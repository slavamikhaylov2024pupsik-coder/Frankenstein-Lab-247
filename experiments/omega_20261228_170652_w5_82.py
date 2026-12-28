import numpy as np

def calculate_stability_cycle(steps=6):
    t = np.linspace(0, 10, steps)
    degradation = 0.5 * np.exp(0.2 * t)
    regeneration = 0.45 * np.sin(2 * np.pi * t) + 0.4
    
    stability = np.clip(100 - degradation * 0.5, 0, 95)
    efficiency = np.clip(85 - (degradation * 0.1), 70, 78)
    
    return np.column_stack((t, degradation, regeneration, stability, efficiency))

data = calculate_stability_cycle(6)

print(f"{'Step_T':<10} | {'Degradation':<12} | {'Regen':<10} | {'Stability':<10} | {'Efficiency':<10}")
print("-" * 65)
for row in data:
    print(f"{row[0]:<10.2f} | {row[1]:<12.4f} | {row[2]:<10.4f} | {row[3]:<10.4f} | {row[4]:<10.4f}")

smiles_unit = "S-C-C-C-S-C(=O)-C=C"
print(f"\nCore Monomer SMILES: {smiles_unit}")