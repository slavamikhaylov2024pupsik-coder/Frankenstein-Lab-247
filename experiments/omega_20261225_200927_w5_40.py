import numpy as np

def simulate_degradation_cycle(cycles=10):
    # Constants
    efficiency_base = 0.82
    degradation_constant = 0.94
    # Initial PFOA concentration in mg/L
    c_pfoa = 100.0
    
    print("Cycle | PFOA Concentration (mg/L) | Efficiency (%)")
    for i in range(cycles):
        # Apply magnetic switching logic
        # Energy conservation constraint: loss proportional to entropy
        energy_loss = 0.05 + (0.02 * np.random.rand())
        current_efficiency = (efficiency_base * degradation_constant) - energy_loss
        
        c_pfoa *= (1 - current_efficiency)
        print(f"{i+1:5d} | {c_pfoa:25.4f} | {current_efficiency*100:14.2f}")

simulate_degradation_cycle()