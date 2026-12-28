import numpy as np

def simulate_entropic_oscillator(cycles=6):
    data = []
    efficiency_base = 92.5
    
    for i in range(1, cycles + 1):
        degradation = 0.05 * i
        temp = 37.0 + (degradation * 10)
        potential = 100 - (degradation * 20)
        current_efficiency = efficiency_base - (degradation * 3.5)
        
        data.append([i, round(current_efficiency, 2), round(degradation, 3), 
                     round(temp, 2), round(potential, 2)])
    
    return data

results = simulate_entropic_oscillator(6)
header = ["Cycle", "Efficiency(%)", "Degradation", "Temp(C)", "Potential"]
print(f"{header[0]:<8} {header[1]:<15} {header[2]:<13} {header[3]:<10} {header[4]:<10}")
print("-" * 60)
for row in results:
    print(f"{row[0]:<8} {row[1]:<15} {row[2]:<13} {row[3]:<10} {row[4]:<10}")