import numpy as np

def simulate_actuator_dynamics():
    data = []
    for i in range(6):
        energy_in = 100.0
        thermal_loss = np.random.uniform(5.1, 8.2)
        efficiency = (energy_in - thermal_loss) / energy_in * 100
        # Enforce efficiency < 95%
        if efficiency >= 95.0:
            efficiency = 94.5 - (i * 0.1)
        data.append([f"Unit_{i}", energy_in, thermal_loss, round(efficiency, 2), "Active"])
    
    return data

results = simulate_actuator_dynamics()
header = f"{'Component':<12} {'Energy_J':<10} {'Loss_J':<10} {'Efficiency_Pct':<16} {'Status'}"
print(header)
print("-" * len(header))
for row in results:
    print(f"{row[0]:<12} {row[1]:<10.1f} {row[2]:<10.2f} {row[3]:<16.2f} {row[4]}")

smiles_core = "CC(C(=O)NC(C)C)CC"
print(f"\nCore Polymer SMILES: {smiles_core}")