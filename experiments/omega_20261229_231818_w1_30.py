import numpy as np
from scipy.integrate import odeint

def simulate_morph_stability(cycles=6):
    data = []
    energy_in = 1.0
    efficiency = 0.94 
    
    def model(v, t, k):
        return -k * v + 0.1
    
    t = np.linspace(0, 1, 10)
    
    for i in range(cycles):
        degradation = np.random.uniform(0.01, 0.05)
        stiffness = 1.0 - (degradation * 0.5)
        
        energy_out = energy_in * efficiency * stiffness
        weights = 0.1 * (1.0 - degradation)
        stability_metric = energy_out / energy_in
        
        data.append([
            i + 1,
            round(degradation, 4),
            round(stiffness, 4),
            round(energy_out, 4),
            round(weights, 4),
            round(stability_metric, 4)
        ])
        
        energy_in = energy_out * 0.99 
        
    return data

results = simulate_morph_stability(6)

print(f"{'Cycle':<8} | {'Degradation':<12} | {'Stiffness':<10} | {'Energy_Out':<12} | {'Weight':<8} | {'Stability':<10}")
print("-" * 80)

for row in results:
    print(f"{row[0]:<8} | {row[1]:<12} | {row[2]:<10} | {row[3]:<12} | {row[4]:<8} | {row[5]:<10}")

for row in results:
    assert row[5] <= 0.95, "Efficiency constraint violated"
    assert row[3] <= 1.0, "Energy conservation violated"