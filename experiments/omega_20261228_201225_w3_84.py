import numpy as np
from rdkit import Chem

# Molecular descriptor for functionalized microplastic-ligand complex
smiles = "C1(C(=O)O)C(C)C(O)C1"
mol = Chem.MolFromSmiles(smiles)

def simulate_filtration_efficiency(t_steps=100):
    np.random.seed(42)
    t = np.linspace(0, t_steps - 1, t_steps)
    
    # Entropy-driven degradation model (Aging)
    aging_factor = 1 - np.exp(-0.05 * t / 10)
    
    # Efficiency capped at 94.5% due to physical noise/diffusion constraints
    efficiency = 94.5 * (1 - np.exp(-0.1 * t / 10)) * (1 - 0.05 * aging_factor)
    
    data = []
    # Step size of 10 to ensure >= 5 rows (0, 10, 20, 30, 40, 50, 60, 70, 80, 90)
    for i in range(0, t_steps, 10):
        data.append([i, round(efficiency[i], 2), round(aging_factor[i], 3)])
    
    return data

print("Time_Step | Efficiency_% | Aging_Index")
print("-" * 35)
results = simulate_filtration_efficiency()
for row in results:
    print(f"{row[0]:9} | {row[1]:12} | {row[2]:11}")