import numpy as np

def simulate_entropy_oscillator(steps=10):
    time = np.linspace(0, 100, steps)
    stress = 100 * np.exp(-0.05 * time) + 20 * np.sin(time)
    efficiency = 0.94 * (1 - 0.1 * np.abs(np.sin(time)))
    
    data = {
        "Time_Step": np.arange(1, steps + 1),
        "Stress_MPa": stress,
        "Ion_Conductivity": 0.05 * stress + 0.1,
        "Degradation_Rate": 0.02 * stress,
        "Efficiency": efficiency,
        "Stability_Index": 1 - (0.01 * np.abs(stress - 50))
    }
    return data

data = simulate_entropy_oscillator(6)
keys = list(data.keys())
print(f"{keys[0]:<10} | {keys[1]:<12} | {keys[2]:<16} | {keys[4]:<10}")
print("-" * 60)
for i in range(6):
    print(f"{data['Time_Step'][i]:<10} | {data['Stress_MPa'][i]:<12.2f} | {data['Ion_Conductivity'][i]:<16.2f} | {data['Efficiency'][i]:<10.4f}")

smiles_representation = "[Li+].[Cl-].O=C(O)c1ccccc1"
print(f"\nCore Molecular Motif: {smiles_representation}")