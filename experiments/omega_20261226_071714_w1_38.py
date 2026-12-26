import numpy as np

def simulate_degradation_cycle(cycles=6):
    data = []
    base_efficiency = 0.94
    
    for i in range(1, cycles + 1):
        decay = 0.05 * np.log(i)
        noise = 0.01 * np.random.normal()
        current_eff = base_efficiency - decay + noise
        power = 150.0 + (i * 2.5)
        threshold = 20.0 + (i * 1.2)
        
        data.append([
            i,
            round(current_eff, 4),
            round(power, 2),
            round(threshold, 2),
            round(0.02 * i, 3),
            "Stable_Fusion" if i > 2 else "Calibration"
        ])
    return data

results = simulate_degradation_cycle()
headers = ["Cycle", "Efficiency", "Harvested_uW", "SNN_Threshold_mV", "Lattice_Damage", "Status"]

print(f"{headers[0]:<6} | {headers[1]:<10} | {headers[2]:<12} | {headers[3]:<16} | {headers[4]:<14} | {headers[5]}")
print("-" * 85)
for row in results:
    print(f"{row[0]:<6} | {row[1]:<10} | {row[2]:<12} | {row[3]:<16} | {row[4]:<14} | {row[5]}")

efficiencies = [row[1] for row in results]
assert max(efficiencies) < 0.95
print("\nValidation: System efficiency constrained below 95% limit.")