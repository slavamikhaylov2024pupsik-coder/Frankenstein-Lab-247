import numpy as np
import networkx as nx
from scipy.integrate import odeint

# Параметры симуляции метастабильного цикла MESE
# Моделирование коэволюции деградации полимера и динамики нейронов FitzHugh-Nagumo

def fhn_system(y, t, I_ext, alpha):
    v, w = y
    # Модифицированная система FitzHugh-Nagumo с питанием от деградации полимера (I_ext)
    dv = v - (v**3) / 3.0 - w + I_ext + alpha * np.sin(t)
    dw = 0.08 * (v + 0.7 - 0.8 * w)
    return [dv, dw]

# Инициализация параметров
time_steps = np.linspace(0, 100, 500)
degradation_rate = 0.015
initial_state = [-1.0, 0.5]

results = []
current_v = initial_state[0]
current_w = initial_state[1]

# Симуляция по шагам цикла деградация-питание-восстановление
t_eval = np.linspace(0, 20, 100)
for i, step in enumerate(range(6)):
    # Ток питания растет по мере старения микропластика (D3) и падает при регенерации
    degradation_energy = 0.5 * np.exp(-0.1 * step) + 0.3 * np.sin(step)
    sol = odeint(fhn_system, [current_v, current_w], t_eval, args=(degradation_energy, 0.05))
    current_v = sol[-1, 0]
    current_w = sol[-1, 1]
    
    # Расчет эффективности цикла (A и не-A одновременно)
    rigidity_index = float(np.clip(1.0 - (step * 0.15), 0.1, 1.0))
    fluidity_index = float(np.clip(step * 0.15, 0.0, 0.9))
    spike_rate = float(np.mean(np.abs(sol[:, 0])))
    degradation_loss = float(degradation_energy * 100.0)
    stability_metric = float(100.0 - abs(rigidity_index - fluidity_index) * 50.0)
    
    results.append({
        "Cycle_Step": step,
        "Rigidity (A)": round(rigidity_index, 3),
        "Fluidity (non-A)": round(fluidity_index, 3),
        "Spike_Rate": round(spike_rate, 3),
        "Degradation_Loss_Pct": round(degradation_loss, 2),
        "Stability_Pct": round(stability_metric, 2)
    })

# Вывод таблицы результатов в консоль
print("Cycle_Step | Rigidity (A) | Fluidity (non-A) | Spike_Rate | Degradation_Loss_Pct | Stability_Pct")
print("-" * 85)
for row in results:
    print(f"{row['Cycle_Step']:<10} | {row['Rigidity (A)']:<12} | {row['Fluidity (non-A)']:<16} | {row['Spike_Rate']:<10} | {row['Degradation_Loss_Pct']:<20} | {row['Stability_Pct']}")