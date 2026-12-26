import numpy as np
import scipy.stats as stats

def simulate_stoichiometric_drift(n_steps=100):
    np.random.seed(42)
    time = np.linspace(0, 10, n_steps)
    drift = np.cumsum(np.random.normal(0, 0.05, n_steps))
    feedback = np.tanh(drift * 0.8) * 0.95
    efficiency = 1.0 - np.abs(drift - feedback) * 0.1
    
    data = []
    for i in range(n_steps):
        data.append({
            'Time_Step': i,
            'Drift': drift[i],
            'Feedback': feedback[i],
            'Efficiency': efficiency[i],
            'Flux': np.exp(-efficiency[i])
        })
    return data

data = simulate_stoichiometric_drift(50)
filtered = [row for row in data if row['Efficiency'] < 0.95]

print(f"{'Time':<10} | {'Drift':<10} | {'Feedback':<10} | {'Efficiency':<10} | {'Flux':<10}")
print("-" * 65)
for row in filtered[:6]:
    print(f"{row['Time_Step']:<10} | {row['Drift']:<10.4f} | {row['Feedback']:<10.4f} | {row['Efficiency']:<10.4f} | {row['Flux']:<10.4f}")

smiles_representation = "O=[Sr].[Cu]=O" 
print(f"\nTarget Molecule SMILES: {smiles_representation}")