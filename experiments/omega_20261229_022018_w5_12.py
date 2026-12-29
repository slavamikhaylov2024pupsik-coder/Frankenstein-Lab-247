import numpy as np

def simulate_cycle(steps=100):
    plastic_load = np.linspace(0.1, 0.9, steps)
    efficiency = 0.94 * (1 - plastic_load**2)
    viscosity = 100 * (1 - plastic_load)
    
    rows = []
    for i in range(steps):
        rows.append({
            'Step': i,
            'Plastic_Load': plastic_load[i],
            'Viscosity_Pa_s': viscosity[i],
            'Efficiency_Pct': efficiency[i] * 100
        })
    return rows

data = simulate_cycle(10)
print(f"{'Step':<6} {'Plastic_Load':<14} {'Viscosity_Pa_s':<16} {'Efficiency_Pct':<16}")
for row in data:
    print(f"{row['Step']:<6} {row['Plastic_Load']:<14.4f} {row['Viscosity_Pa_s']:<16.4f} {row['Efficiency_Pct']:<16.4f}")

pet_smiles = "C1=CC(=CC=C1C(=O)OCCC(=O)O)C(=O)O"
print(f"\nMolecular Scaffold: {pet_smiles}")