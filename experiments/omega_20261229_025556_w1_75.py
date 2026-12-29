import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp
from brian2 import *

# Параметры симуляции физического цикла: деградация -> генерация энергии -> спайковая регуляция
np.random.seed(42)

# 1. Моделирование механического напряжения и деградации (Maxwell fluid + Eyring viscosity аналог)
time_steps = 100
t = np.linspace(0, 10, time_steps)

def degradation_power_model(t):
    # Противоречие: жесткость материала падает при деградации, но высвобождает энергоресурс
    stress = 10.0 * np.exp(-0.2 * t) + 2.0 * np.sin(t)
    degradation_rate = np.abs(np.gradient(stress)) # Деградация как источник энергии
    power_harvested = degradation_rate * 1.55     # Энергия от разрушения связей (эВ/сек)
    return stress, power_harvested

stress_curve, power_curve = degradation_power_model(t)

# 2. Интеграция с SNN (Brian2) для управления критичностью сети
start_scope()
defaultclock.dt = 0.1 * ms

# Спайковые нейроны, питающиеся от энергии деградации
eqs = '''
dv/dt = (power_harvested_i - v) / (10*ms) : 1
power_harvested_i : 1
'''
group = NeuronGroup(6, eqs, threshold='v > 1.0', reset='v = 0', method='euler')
group.power_harvested_i = power_curve[0]

# Мониторинг спайков
spikemon = SpikeMonitor(group)
statemon = StateMonitor(group, 'v', record=True)

run(100 * ms)

# 3. Расчет табличных метрик стабильности и пластичности (D2)
results_table = []
for i in range(len(t[::15])):
    idx = i * 15
    current_stress = stress_curve[idx]
    current_power = power_curve[idx]
    
    # Расчет параметров пластичности и стабильности
    plasticity = float(np.clip(1.0 / (1.0 + current_stress), 0.05, 0.95))
    dynamical_stability = float(np.clip(np.exp(-0.1 * current_stress), 0.05, 0.95))
    criticality_distance = float(np.clip(abs(current_power - 0.5), 0.01, 0.99))
    
    # Эффективность преобразования деградации в стабильный цикл (ограничена < 95%)
    efficiency = float(min(91.4, 45.0 + 40.0 * plasticity * (1.0 - criticality_distance)))
    
    results_table.append({
        "Step": int(idx),
        "Stress_MPa": round(float(current_stress), 3),
        "Degr_Power_uW": round(float(current_power * 10), 3),
        "Plasticity": round(plasticity, 3),
        "Stability": round(dynamical_stability, 3),
        "Criticality": round(criticality_distance, 3),
        "Cycle_Eff_%": round(efficiency, 2)
    })

# Вывод результатов в консоль в виде структурированной таблицы
print("Step | Stress_MPa | Degr_Power_uW | Plasticity | Stability | Criticality | Cycle_Eff_%")
print("-" * 75)
for row in results_table:
    print(f"{row['Step']:4d} | {row['Stress_MPa']:10.3f} | {row['Degr_Power_uW']:13.3f} | {row['Plasticity']:10.3f} | {row['Stability']:9.3f} | {row['Criticality']:11.3f} | {row['Cycle_Eff_%']:11.2f}")