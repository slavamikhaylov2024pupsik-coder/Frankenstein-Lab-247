import numpy as np
from brian2 import ms

def simulate_oscillator(iterations=1000):
    tau = 10 * ms
    v_th = 1.0
    v_reset = 0.0
    decay_rate = 0.05
    recovery_rate = 0.02
    
    v = 0.0
    states = []
    
    for i in range(iterations):
        current = np.random.normal(0.5, 0.1)
        v += current - (decay_rate * v) + (recovery_rate * (1 - v))
        
        fired = 0
        if v >= v_th:
            v = v_reset
            fired = 1
            
        states.append([i, round(v, 4), fired, round(0.92 - (0.01 * decay_rate), 4)])
        
    return states

data = simulate_oscillator(6)
header = f"{'Step':<6} | {'Potential':<10} | {'Spike':<6} | {'Efficiency':<10}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row[0]:<6} | {row[1]:<10} | {row[2]:<6} | {row[3]:<10}")