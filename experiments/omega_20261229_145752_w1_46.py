import numpy as np
from scipy.integrate import odeint
import pandas as pd

# Моделирование системы: Деградация как источник энергии для SNN-регенерации
# Формула напряжения: V = k * ln(Degradation_Rate) + Alpha * Delta_T

def system_dynamics(y, t, alpha, beta, sigma):
    # y[0] - структурная целостность (Rigid), y[1] - концентрация "топлива" (Fluid)
    # y[2] - активность нейронной сети (SNN)
    rigid, fluid, snn = y
    
    # Скорость деградации питает SNN
    deg_rate = alpha * rigid * (1 - fluid)
    
    # Динамика SNN (на базе D3: переход к хаосу при sigma=1)
    dsnn_dt = -snn + sigma * np.tanh(snn + deg_rate)
    
    # Регенерация: SNN управляет восстановлением структуры за счет fluid
    drigid_dt = -deg_rate + beta * snn * fluid
    dfluid_dt = -beta * snn * fluid + 0.1 * (1 - fluid) # Медленный приток извне/диффузия
    
    return [drigid_dt, dfluid_dt, dsnn_dt]

# Параметры
t = np.linspace(0, 100, 6)
y0 = [0.95, 0.5, 0.1] # Начальное состояние (Целостность, Топливо, Активность)
alpha = 0.2  # Коэффициент распада
beta = 0.4   # Коэффициент нейро-регенерации
sigma = 1.2  # Параметр связности нейронов (режим слабой турбулентности)

sol = odeint(system_dynamics, y0, t, args=(alpha, beta, sigma))

# Формирование таблицы результатов
data = []
for i in range(len(t)):
    integrity = sol[i, 0] * 100
    fuel = sol[i, 1] * 100
    snn_act = sol[i, 2]
    voltage = 0.5 * np.log(1 + snn_act) + 0.12 # Эффективность < 95%
    efficiency = (voltage / 0.8) * 100 # Относительно теоретического максимума
    
    data.append({
        "Time (s)": round(t[i], 2),
        "Integrity (%)": round(integrity, 2),
        "Fuel Level (%)": round(fuel, 2),
        "SNN Activity": round(snn_act, 4),
        "Voltage (V)": round(voltage, 4),
        "Cycle Efficiency (%)": round(efficiency, 2)
    })

df = pd.DataFrame(data)
print(df.to_string(index=False))

# SMILES для метастабильного электролита (Ionic Liquid Hybrid)
# [C1=CN(C=C1)C]1=CC=CC=C1.F[P-](F)(F)(F)(F)F
# Название: 1-Methyl-3-phenylimidazolium hexafluorophosphate derivative