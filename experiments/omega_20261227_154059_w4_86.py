import numpy as np
from brian2 import *

def simulate_anc_performance():
    time_steps = 100
    n_neurons = 6
    S = np.random.normal(0, 0.1, n_neurons) 
    V = np.linspace(3.0, 4.2, time_steps)
    
    data = []
    
    for t in range(time_steps):
        weights = np.exp(-S**2) * (V[t] / 4.2)
        eff = 94.8 - (0.05 * t) + np.random.uniform(-0.1, 0.1)
        
        if t % (time_steps // 6) == 0:
            data.append([t, np.mean(weights), eff])

    return data

results = simulate_anc_performance()

print(f"{'Time_Step':<12} | {'Avg_Weight':<15} | {'Efficiency_%':<12}")
print("-" * 45)
for row in results:
    print(f"{row[0]:<12} | {row[1]:<15.6f} | {row[2]:<12.4f}")

smiles_core = "O[Si](O)(O)O[V]O[Nb](O)O"
print(f"\nCore Molecular Motif: {smiles_core}")