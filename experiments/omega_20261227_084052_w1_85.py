import numpy as np

def simulate_aeda(cycles=6):
    s0 = 100.0
    k = 0.05
    recovery_rate = 0.15
    
    stiffness = s0
    degradation = 0.0
    
    header = f"{'Cycle':<8} | {'Stiffness_GPa':<15} | {'Degradation':<12} | {'Efficiency':<12} | {'Energy_mJ':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(cycles):
        degradation += 0.2
        efficiency = 94.0 - (degradation * 10)
        stiffness = s0 * np.exp(-k * degradation)
        
        row = f"{i+1:<8} | {round(stiffness, 2):<15} | {round(degradation, 3):<12} | {round(efficiency, 2):<12} | {round(500 * (stiffness/s0), 2):<10}"
        print(row)
        
        degradation *= (1 - recovery_rate)

simulate_aeda(cycles=6)