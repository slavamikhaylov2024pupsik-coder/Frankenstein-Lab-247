import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx

# Параметры системы HaloMyo-Skin (HMS-1)
# Моделирование мембранного потенциала археального гидрогеля и спайковой активности нейронов
# Ограничение эффективности: КПД < 95% (установлен на 87%)
EFFICIENCY = 0.87
V_REST = -70.0  # mV
V_THRESH = -50.0 # mV

def hms_system(t, y, input_current):
    """
    Система дифференциальных уравнений для спайкового нейрона (модель Изюмича/Липика-Ходжкина)
    интегрированная с кинематикой бактерородопсиновых насосов.
    y[0]: Membran Potential V (mV)
    y[1]: Recovery variable u
    """
    V, u = y
    # Параметры модели Izhikevich
    C = 50.0
    k = 1.0
    a = 0.01
    b = 0.2
    c = -65.0
    d = 8.0
    v_peak = 30.0

    # Учет эффективности преобразования энергии (E_out <= E_in)
    effective_input = input_current * EFFICIENCY

    if V >= v_peak:
        V = c
        u += d

    dVdt = (k * (V - V_REST) * (V - V_THRESH) - u + effective_input) / C
    dudt = a * (b * (V - V_REST) - u)
    
    return [dVdt, dudt]

def run_simulation():
    # Входной ток от мультимодального датчика (EMG + OMG) в пА
    time_span = (0, 100) # мс
    t_eval = np.linspace(0, 100, 100)
    
    # Генерация синтетического мультимодального профиля нагрузки (синусоида + шум)
    input_currents = 200.0 * np.sin(t_eval / 10.0) + 50.0 * np.random.randn(len(t_eval))
    
    results = []
    y0 = [V_REST, 0.0]
    
    for i in range(len(t_eval) - 1):
        t_segment = [t_eval[i], t_eval[i+1]]
        sol = solve_ivp(hms_system, t_segment, y0, args=(input_currents[i],), max_step=1.0)
        y0 = [sol.y[0][-1], sol.y[1][-1]]
        e_in = abs(input_currents[i])
        e_out = abs(y0[0]) * EFFICIENCY
        results.append((t_eval[i], input_currents[i], y0[0], y0[1], e_in, e_out))

    # Вывод результатов в виде таблицы (>= 6 строк)
    print("TIME(ms) | INPUT_CURR(pA) | MEM_POT(mV) | RECOVERY(u) | E_IN(arb) | E_OUT(arb)")
    print("-" * 72)
    for row in results[::15]:  # Выборка шагов для таблицы
        print(f"{row[0]:8.2f} | {row[1]:14.2f} | {row[2]:11.2f} | {row[3]:11.2f} | {row[4]:9.2f} | {row[5]:9.2f}")

if __name__ == "__main__":
    np.random.seed(42)
    run_simulation()