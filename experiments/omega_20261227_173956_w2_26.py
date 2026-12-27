import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp

# Определение электрохимического наблюдателя (D2: Lithium-ion battery UIE)
def battery_dynamics(t, y, I_load):
    SOC, V_overpotential = y
    Q_max = 3600.0 # C
    R_internal = 0.05 # Ohm
    C_dl = 1000.0 # F
    d_soc = -I_load / Q_max
    d_v = -V_overpotential / (R_internal * C_dl) + I_load / C_dl
    return [d_soc, d_v]

# Запуск модели батареи для получения динамического смещения
t_eval = np.linspace(0, 0.1, 1000)
I_profile = 5.0 * np.sin(2 * np.pi * 10 * t_eval) # 5A нагрузка
sol = solve_ivp(battery_dynamics, [0, 0.1], [0.85, 0.0], t_eval=t_eval, args=(5.0,))
soc_trace = sol.y[0]

# 3. Анализ и генерация табличных метрик эффективности
G_net = nx.erdos_renyi_graph(6, 0.5, seed=42)

efficiency_metrics = []
for i, node in enumerate(G_net.nodes):
    soc_val = float(soc_trace[i * 100 % len(soc_trace)])
    voltage_est = 3.7 + soc_val * 0.5
    current_load = float(I_profile[i * 100 % len(I_profile)])
    
    eff = min(94.8, 85.0 + 9.8 * soc_val - abs(current_load) * 0.12)
    coherence = float(np.mean(soc_trace))
    
    efficiency_metrics.append({
        "Node": f"Omega_Node_{i}",
        "SOC_Level": round(soc_val, 4),
        "Voltage_V": round(voltage_est, 3),
        "Current_A": round(current_load, 3),
        "Coherence_Hz": round(coherence * 50, 2),
        "Efficiency_Pct": round(eff, 2)
    })

# Вывод результатов в жестком табличном формате (>= 5 строк)
print("Table: Omega-Core Multi-Domain Bridge Performance Metrics")
print("-" * 85)
header = f"{'Node ID':<15} | {'SOC':<8} | {'Voltage (V)':<12} | {'Current (A)':<12} | {'Coherence':<10} | {'Eff (%)':<8}"
print(header)
print("-" * 85)
for row in efficiency_metrics:
    print(f"{row['Node']:<15} | {row['SOC_Level']:<8} | {row['Voltage_V']:<12} | {row['Current_A']:<12} | {row['Coherence_Hz']:<10} | {row['Efficiency_Pct']:<8}")
print("-" * 85)