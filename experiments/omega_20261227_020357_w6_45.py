import numpy as np
from scipy.integrate import odeint
import sys

def simulate_paraconsistent_cycle():
    # Параметры модели: Жесткость/Текучесть (A и non-A) через степень полимеризации P и уровень возбуждения сети N
    time_steps = np.linspace(0, 10, 100)
    
    # Кинетические уравнения паранепротиворечивого цикла:
    # dP/dt = -k1 * P * N (деградация жесткой матрицы от активности)
    # dN/dt = k2 * P - k3 * N (генерация спайков за счет деградации + затухание)
    def derivative(y, t, k1, k2, k3):
        P, N = y
        dPdt = -k1 * P * N + 0.1 * (1.0 - P) # Самовосстановление
        dNdt = k2 * P - k3 * N
        return [dPdt, dNdt]

    k1, k2, k3 = 0.35, 0.85, 0.50
    y0 = [0.95, 0.10] # Начальное состояние: высокая жесткость, низкая активность
    solution = odeint(derivative, y0, time_steps, args=(k1, k2, k3))
    
    P_vals = solution[:, 0]
    N_vals = solution[:, 1]
    
    # Расчет эффективности цикла (ограничена термодинамически < 95%)
    efficiency = 100.0 * (1.0 / (1.0 + np.exp(-(P_vals * N_vals)))) * 0.92
    
    # Формирование таблицы результатов (>= 6 строк)
    print("Time\tPolymer_Rigidity(A)\tNetwork_Activity(non-A)\tCriticality_Distance\tEfficiency(%)")
    print("-" * 80)
    
    table_data = []
    indices = np.linspace(0, len(time_steps)-1, 7, dtype=int)
    for idx in indices:
        t = time_steps[idx]
        p = P_vals[idx]
        n = N_vals[idx]
        crit_dist = abs(1.0 - (p * n * 2.5)) # Метрика близости к критичности
        eff = efficiency[idx]
        table_data.append((t, p, n, crit_dist, eff))
        print(f"{t:.2f}\t{p:.4f}\t\t{n:.4f}\t\t{crit_dist:.4f}\t\t{eff:.2f}")

    return table_data

if __name__ == "__main__":
    simulate_paraconsistent_cycle()