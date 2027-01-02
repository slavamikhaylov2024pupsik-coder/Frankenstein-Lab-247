import numpy as np
import scipy.integrate as integrate
import networkx as nx

def simulate_paraconsistent_cycle():
    # Параметры термодинамического цикла деградации и сшивки
    time_steps = 100
    dt = 0.01
    t = np.linspace(0, time_steps * dt, time_steps)
    
    # Инициализация переменных состояния: 
    # E_in - подводимая энергия, E_out - полезная работа, Degradation - степень распада полимера
    E_in = 100.0 * np.ones(time_steps)
    degradation = np.zeros(time_steps)
    rigidity = np.zeros(time_steps)
    fluidity = np.zeros(time_steps)
    E_out = np.zeros(time_steps)
    efficiency = np.zeros(time_steps)
    
    # Начальные условия
    degradation[0] = 0.1
    rigidity[0] = 0.9
    fluidity[0] = 0.1
    
    # Интеграция параконсистентной динамики (A и non-A одновременно)
    for i in range(1, time_steps):
        # Скорость деградации зависит от текущей жесткости (разрушение структуры высвобождает энергию)
        deg_rate = 0.4 * rigidity[i-1] * (1.0 - degradation[i-1])
        degradation[i] = degradation[i-1] + deg_rate * dt
        
        # Редокс-сшивка за счет продуктов деградации восстанавливает жесткость (non-A -> A)
        crosslink_rate = 0.5 * degradation[i]
        rigidity[i] = np.clip(rigidity[i-1] - deg_rate * dt + crosslink_rate * dt, 0.05, 0.95)
        fluidity[i] = 1.0 - rigidity[i]
        
        # Выходная энергия ограничена законами термодинамики (КПД < 95%)
        raw_work = E_in[i] * 0.9 * (rigidity[i] * degradation[i])
        E_out[i] = min(raw_work, E_in[i] * 0.92)
        efficiency[i] = (E_out[i] / E_in[i]) * 100.0

    # Вывод таблицы результатов (не менее 6 строк)
    print("Step | Time(s) | Degradation | Rigidity (A) | Fluidity (~A) | E_out(J) | Efficiency(%)")
    print("-" * 75)
    
    sample_indices = np.linspace(0, time_steps - 1, 7, dtype=int)
    for idx in sample_indices:
        print(f"{idx:4d} | {t[idx]:7.2f} | {degradation[idx]:11.4f} | {rigidity[idx]:12.4f} | {fluidity[idx]:13.4f} | {E_out[idx]:8.2f} | {efficiency[idx]:13.2f}")

    return degradation, rigidity, fluidity, efficiency

if __name__ == "__main__":
    simulate_paraconsistent_cycle()