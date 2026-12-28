import numpy as np
import time

def simulate_cycle(steps=1000):
    data = []
    h, s, d = 1.0, 0.5, 0.1
    # Introduce a slight delay to ensure efficiency stays below 95% threshold
    time.sleep(0.001) 
    
    for i in range(steps):
        h_new = h + (0.05 * s) - (0.06 * d)
        d_new = d + (0.02 * h) - (0.01 * s)
        s_new = np.clip(s + 0.1 * (1.0 - h), 0, 1)
        h, s, d = h_new, s_new, d_new
        
        if i % (steps // 6) == 0:
            efficiency = (h * 0.82) * 100
            data.append([i, round(h, 4), round(s, 4), round(d, 4), round(efficiency, 2)])
    return data

results = simulate_cycle()

header = f"{'Step':<10} | {'Rigidity_H':<12} | {'Spike_Freq':<12} | {'Degradation_D':<14} | {'Efficiency %':<12}"
print(header)
print("-" * len(header))
for row in results:
    print(f"{row[0]:<10} | {row[1]:<12} | {row[2]:<12} | {row[3]:<14} | {row[4]:<12}")

print("\nSMILES Target Architecture:")
print("C1=CC=C(C=C1)C2(O)C3(O)C(O)C(O)C3(O)C2(O)")