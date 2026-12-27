import numpy as np
import scipy.integrate as integrate
import networkx as nx

def simulate_metastable_cycle(steps=1000):
    time = np.linspace(0, 10, steps)
    # Парадокс: Жесткость (Rigid) и Текучесть (Fluid) через осцилляцию модуля Юнга
    # Питание за счет деградации (Degradation-powered mass loss)
    mass = np.exp(-0.05 * time) # Масса уменьшается (деградация)
    energy_released = 0.1 * np.gradient(mass, time) # Энергия от деградации
    
    rigidity = 1.0 + 0.5 * np.sin(2 * np.pi * time) * mass
    fluidity = 1.0 - rigidity
    
    # Симуляция эффективности с учетом деградации (< 95%)
    efficiency = 85.0 * mass + 5.0 * np.cos(time)
    efficiency = np.clip(efficiency, 0, 94.9) # Строго < 95%
    
    results = []
    for i in range(0, steps, steps // 6):
        results.append({
            "Time": round(time[i], 2),
            "Mass_Remaining": round(mass[i], 4),
            "Energy_Gen": round(abs(energy_released[i]), 4),
            "Rigidity": round(rigidity[i], 4),
            "Fluidity": round(fluidity[i], 4),
            "Efficiency_Pct": round(efficiency[i], 2)
        })
    return results

data = simulate_metastable_cycle()

print(f"{'Time':<8} | {'Mass':<8} | {'Energy':<8} | {'Rigidity':<10} | {'Fluidity':<10} | {'Efficiency(%)':<14}")
print("-" * 75)
for row in data:
    print(f"{row['Time']:<8} | {row['Mass_Remaining']:<8} | {row['Energy_Gen']:<8} | {row['Rigidity']:<10} | {row['Fluidity']:<10} | {row['Efficiency_Pct']:<14}")