import numpy as np
import pandas as pd

def calculate_stability(load, degradation_rate):
    # Efficiency capped at 94% (0.94)
    efficiency = 0.94 * (1 - (0.1 * load) / (degradation_rate + 0.01))
    return max(0, min(0.94, efficiency))

def simulate_neural_load():
    loads = [0.1, 0.3, 0.5, 0.7, 0.9, 1.0]
    data = []
    
    for load in loads:
        deg = np.random.uniform(0.1, 0.5)
        eff = calculate_stability(load, deg)
        flux = eff * 1000
        data.append([load, deg, eff, flux])
    
    df = pd.DataFrame(data, columns=["Load", "Degradation", "Efficiency", "Flux (mW)"])
    print(df.to_string(index=False))

simulate_neural_load()

huperzine_a_smiles = "CC1=C2C(CC3(C1=CCN2)CC(=O)NC3=C)CC=C"
print(f"\nTarget Molecule SMILES: {huperzine_a_smiles}")