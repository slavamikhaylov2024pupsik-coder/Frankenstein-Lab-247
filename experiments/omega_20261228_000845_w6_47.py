import numpy as np
import networkx as nx
from scipy.integrate import odeint

def degradation_fluid_dynamics(y, t, k_deg, k_reg):
    """
    Simulates the paraconsistent state: 
    y[0]: Rigidity Index (R)
    y[1]: Fluidity/Degradation Index (F)
    Coupled differential equation maintaining a non-equilibrium steady state.
    """
    R, F = y
    dRdt = -k_deg * R * F + k_reg * (1.0 - R)
    dFdt = k_deg * R * F - 0.5 * k_reg * F
    return [dRdt, dFdt]

# Параметры системы
k_deg = 0.35
k_reg = 0.25
initial_state = [0.9, 0.1] # Высокая жесткость, низкая текучесть
time_points = np.linspace(0, 50, 100)

# Интегрирование модели
solution = odeint(degradation_fluid_dynamics, initial_state, time_points, args=(k_deg, k_reg))

# Расчет эффективности стационарного цикла и генерации энергии
energy_output = solution[:, 1] * 12.4 # Условные единицы мощности от деградации
structural_integrity = solution[:, 0] * 100.0 # Процент жесткости

print("Time(s) | Rigidity(%) | Fluidity(F) | Power_Gen(mW) | SLAM_Accuracy(%) | Degradation_State")
print("-" * 75)
for i in range(0, len(time_points), 15):
    t_val = time_points[i]
    rig_val = structural_integrity[i]
    fluid_val = solution[i, 1]
    pow_val = energy_output[i]
    slam_acc = max(40.0, 95.0 - (100.0 - rig_val) * 0.4) # Эффективность падает с потерей жесткости
    state_str = "STABLE_FUSION" if rig_val > 30 else "CRITICAL_MELT"
    print(f"{t_val:7.2f} | {rig_val:11.2f} | {fluid_val:11.4f} | {pow_val:13.2f} | {slam_acc:16.2f} | {state_str}")