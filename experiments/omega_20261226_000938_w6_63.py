import numpy as np

def simulate_filtration_efficiency():
    # Параметры системы: Эффективность очистки (n), Энергия регенерации (E)
    # Физический предел: 95% (задано условием)
    time_steps = 10
    efficiency = 0.94 # Реалистичная эффективность
    energy_input = 100.0 # Joules
    
    # Константа затухания регенеративной способности MOF
    degradation_rate = 0.005 
    
    results = []
    current_energy = energy_input
    
    for t in range(time_steps):
        # Эффективность падает при деградации материала
        net_efficiency = efficiency - (degradation_rate * t)
        # Энергия, затрачиваемая на магнитную перестройку метаструктуры
        consumed_energy = current_energy * 0.12 
        current_energy -= consumed_energy
        
        results.append((t, net_efficiency * 100, consumed_energy))
        
    print("Time | Efficiency (%) | Consumed Joules")
    for r in results:
        print(f"{r[0]:2d}   | {r[1]:13.2f} | {r[2]:15.2f}")

if __name__ == "__main__":
    simulate_filtration_efficiency()