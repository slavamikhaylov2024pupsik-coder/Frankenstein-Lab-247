import numpy as np

# Model constants for the Degradation-Powered Oscillator
N_NEURONS = 100
THRESHOLD_V = 0.5 
DEGRADATION_RATE = 0.02 

def simulate_cycle(steps=1000):
    results = []
    v = np.random.rand(N_NEURONS)
    for i in range(steps):
        v += np.random.normal(0, DEGRADATION_RATE, N_NEURONS)
        spikes = v > THRESHOLD_V
        v[spikes] = 0 
        
        if i % 200 == 0:
            efficiency = (1.0 - (np.sum(spikes)/N_NEURONS)) * 0.92
            results.append([i, np.mean(v), int(np.sum(spikes)), float(efficiency)])
    return results

data = simulate_cycle()

print(f"{'Cycle_Step':<12} | {'Avg_Potential':<15} | {'Active_Contacts':<15} | {'Energy_Eff':<10}")
print("-" * 65)
for row in data:
    print(f"{row[0]:<12} | {row[1]:<15.4f} | {row[2]:<15} | {row[3]:<10.4f}")

smiles = "C[Si](C)(O)O[Si](C)(C)O" 
print(f"\nPolymer_Matrix_SMILES: {smiles}")