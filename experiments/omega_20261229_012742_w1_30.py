import numpy as np
import tabulate

def simulate_entropy_oscillator(steps=10):
    data = []
    energy_input = 100.0
    
    for i in range(steps):
        noise = np.random.normal(0, 2.5)
        relaxation = 0.85 * (energy_input - abs(noise))
        efficiency = (relaxation / energy_input) * 100
        
        data.append([
            i + 1,
            round(energy_input, 2),
            round(abs(noise), 2),
            round(relaxation, 2),
            round(efficiency, 2)
        ])
        energy_input = relaxation + 10
        
    return data

results = simulate_entropy_oscillator(6)
headers = ["Step", "Input_Energy", "Entropy_Loss", "Output_Work", "Efficiency_%"]
print(tabulate.tabulate(results, headers=headers, tablefmt="grid"))

smiles_prototype = "C1(C(C(C(C(C1O)O)O)O)O)O"
print(f"\nSynthetic Interface SMILES: {smiles_prototype}")