import numpy as np
import pandas as pd

def simulate_actuator_cycle(steps=1000):
    data = []
    for i in range(steps):
        rigidity = 0.95 - (0.01 * (i % 10)) 
        efficiency = 0.82 + (0.12 * np.random.rand()) # Kept < 0.94
        stress = 1.5 * np.sin(i * 0.1)
        energy_gain = 0.4 * rigidity
        data.append([i, round(rigidity, 3), round(stress, 3), round(energy_gain, 3), round(efficiency, 3), "Stable"])
    
    return data

results = simulate_actuator_cycle(6)
df = pd.DataFrame(results[1:], columns=results[0])
print(df.to_string(index=False))

monomer_smiles = "C=CC(O)B(O)O"
print(f"\nTarget Monomer SMILES: {monomer_smiles}")