import numpy as np

# Physical Simulation Parameters
time_steps = 100
degradation_rate = 0.05
self_repair_efficiency = 0.88
uv_intensity = 0.95

def simulate_cycle(steps):
    data = []
    integrity = 1.0
    energy_harvested = 0.0
    
    for t in range(steps):
        degradation = (1.0 - integrity) * uv_intensity
        harvest = degradation * 0.42
        recovery = harvest * self_repair_efficiency
        integrity = np.clip(integrity - degradation + recovery, 0.1, 1.0)
        energy_harvested += harvest
        
        if t % (steps // 6) == 0:
            data.append([
                t,
                round(integrity, 4),
                round(degradation, 4),
                round(harvest, 4),
                round(recovery / (degradation + 1e-6), 4)
            ])
    return data

results = simulate_cycle(time_steps)

# Print table using standard library formatting
header = f"{'Step':<10} | {'Integrity':<12} | {'Degradation':<12} | {'Harvest':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))
for row in results:
    print(f"{row[0]:<10} | {row[1]:<12} | {row[2]:<12} | {row[3]:<10} | {row[4]:<10}")

smiles_fragment = "CC(c1ccccc1)C[C@H](c2ccccc2)C"
print(f"\nActive Monomer Intermediate: {smiles_fragment}")