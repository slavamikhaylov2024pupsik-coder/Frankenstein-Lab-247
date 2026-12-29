import numpy as np
import scipy.integrate as integrate
import networkx as nx

# Параметры моделирования параконсистентного цикла
np.random.seed(42)
time_steps = 100
dt = 0.01
t = np.linspace(0, 1.0, time_steps)

# 1. Физическая модель: Жесткость (A) vs Текучесть/Деградация (non-A)
def rigid_fluid_cycle(t_arr):
    qbic_rigidity = np.exp(-t_arr * 1.5) * np.cos(2 * np.pi * 5 * t_arr) + 1.0
    polaron_fluidity = 1.0 - np.exp(-t_arr * 2.0) * np.sin(2 * np.pi * 5 * t_arr)
    stable_fusion = qbic_rigidity * 0.5 + polaron_fluidity * 0.5
    efficiency = 75.0 + 15.0 * np.sin(2 * np.pi * t_arr) 
    return qbic_rigidity, polaron_fluidity, stable_fusion, efficiency

q_rig, p_flu, syn_cyc, eff = rigid_fluid_cycle(t)

# 2. Формирование табличного отчета ( >= 5 строк)
table_data = []
for i in range(len(t)):
    if i % (time_steps // 6) == 0 and len(table_data) < 7:
        step_id = len(table_data) + 1
        rig = round(q_rig[i], 4)
        flu = round(p_flu[i], 4)
        fus = round(syn_cyc[i], 4)
        ef  = round(eff[i], 2)
        status = "STABLE_FUSION" if ef < 95.0 else "OVER_CRITICAL"
        table_data.append((step_id, rig, flu, fus, ef, status))

print("=== PARACONSISTENT FUSION ARCHITECTURAL REPORT ===")
print(f"{'Step':<6} | {'Rigidity(A)':<12} | {'Fluidity(~A)':<12} | {'Fusion(A&~A)':<14} | {'Eff(%)':<8} | {'Status':<15}")
print("-" * 75)
for row in table_data:
    print(f"{row[0]:<6} | {row[1]:<12} | {row[2]:<12} | {row[3]:<14} | {row[4]:<8} | {row[5]:<15}")