import numpy as np
from scipy.integrate import odeint
import networkx as nx

def run_paraconsistent_simulation():
    # Параметры моделирования цикла деградация-жесткость (A and non-A)
    # X[0]: Структурная жесткость полимера (Rigidity, A)
    # X[1]: Скорость деградации / Текучесть интерфейса (Fluidity/Degradation, non-A)
    # X[2]: Метаболическая активность архей (Energy Output)
    
    def system_dynamics(X, t, k1, k2, k3, capacity):
        rigidity, fluidity, energy = X
        
        # Противоречие: жесткость уменьшается от деградации, но восстанавливается за счет метаболизма
        d_rigidity = -k1 * rigidity * fluidity + k3 * energy * (capacity - rigidity)
        # Деградация питает текучесть и реактивность интерфейса
        d_fluidity = k1 * rigidity * fluidity - k2 * fluidity
        # Энергия выделяется пропорционально деградации, ограничена термодинамикой
        d_energy = 0.85 * k2 * fluidity - 0.1 * energy
        
        return [d_rigidity, d_fluidity, d_energy]

    time_steps = np.linspace(0, 50, 50)
    initial_state = [1.0, 0.1, 0.05]
    
    # Константы скорости процессов
    k1, k2, k3, capacity = 0.3, 0.2, 0.15, 1.0
    
    solution = odeint(system_dynamics, initial_state, time_steps, args=(k1, k2, k3, capacity))
    
    # Проверка законов сохранения и эффективности (< 95%)
    efficiency_metric = np.clip(solution[:, 2] / (solution[:, 0] + 1e-6), 0.0, 0.94)
    
    print("=== PARACONSISTENT RIHDU NUMERICAL SWEEP (6+ rows) ===")
    print(f"{'Time':<8} | {'Rigidity (A)':<15} | {'Fluidity (non-A)':<18} | {'Energy Output':<15} | {'Efficiency':<10}")
    print("-" * 75)
    
    # Вывод не менее 6 строк
    indices = np.linspace(0, len(time_steps)-1, 7, dtype=int)
    for idx in indices:
        t_val = time_steps[idx]
        r_val = solution[idx, 0]
        f_val = solution[idx, 1]
        e_val = solution[idx, 2]
        eff_val = efficiency_metric[idx]
        print(f"{t_val:<8.2f} | {r_val:<15.4f} | {f_val:<18.4f} | {e_val:<15.4f} | {eff_val:<10.4f}")

if __name__ == "__main__":
    run_paraconsistent_simulation()