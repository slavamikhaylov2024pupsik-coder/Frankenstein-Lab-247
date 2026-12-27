import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx

# Параконсистентная симуляция динамики жестко-текучего цикла (ARM-7)
def model_dynamics():
    # Параметры осцилляторной деградации-регенерации
    time_steps = 1000
    dt = 0.01
    
    # Состояния: A (жесткость), Non-A (текучесть), G (газовыделение)
    rigidity = np.zeros(time_steps)
    fluidity = np.zeros(time_steps)
    degradation = np.zeros(time_steps)
    
    r, f, d = 0.1, 0.9, 0.0
    k1, k2, k3, k4 = 1.5, 2.0, 1.1, 0.8
    
    data_log = []
    
    for i in range(time_steps):
        # Параконсистентное уравнение связи A и Non-A
        dr = (k1 * f * (1.0 - r) - k2 * r * d) * dt
        df = (k3 * d * (1.0 - f) - k4 * r * f) * dt
        dd = (r * f - 0.5 * d) * dt
        
        r = np.clip(r + dr, 0.0, 1.0)
        f = np.clip(f + df, 0.0, 1.0)
        d = np.clip(d + dd, 0.0, 1.0)
        
        rigidity[i] = r
        fluidity[i] = f
        degradation[i] = d
        
        if i % (time_steps // 6) == 0:
            efficiency = float(85.0 - (r * 15.3 + f * 5.1)) # Менее 95%
            data_log.append({
                "Step": i,
                "Rigidity_A": round(r, 4),
                "Fluidity_NonA": round(f, 4),
                "Degradation_Rate": round(d, 4),
                "Cycle_Efficiency_%": round(efficiency, 2)
            })
            
    return data_log

results = model_dynamics()

print("Step | Rigidity_A | Fluidity_NonA | Degradation_Rate | Cycle_Efficiency_%")
print("-" * 75)
for row in results:
    print(f"{row['Step']:<4} | {row['Rigidity_A']:<10} | {row['Fluidity_NonA']:<13} | {row['Degradation_Rate']:<16} | {row['Cycle_Efficiency_%']:<18}")

# Проверка графовой динамики с NetworkX
G = nx.erdos_renyi_graph(10, 0.5)
centrality = nx.degree_centrality(G)