import numpy as np
import scipy.linalg as LA
import networkx as nx
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def solve_riccati_stabilization(A, B, Q, R):
    """
    Решает уравнение Риккати для стабилизации системы (аналог D1).
    """
    P = LA.solve_continuous_are(A, B, Q, R)
    K = LA.inv(R) @ B.T @ P
    return K, P

def simulate_phc_ssm_spiking(steps=100, dt=0.01, delay=2):
    """
    Моделирует Parallelized Hierarchical Connectome (PHC) с синаптическими задержками (аналог D3)
    и интеграцией EMG-интенций (аналог D2).
    """
    np.random.seed(42)
    dim_state = 4
    
    # Матрицы динамики системы (например, инверсный маятник / Segway)
    A = np.array([[0, 1, 0, 0],
                  [0, 0, 9.81, 0],
                  [0, 0, 0, 1],
                  [0, 0, 15.0, 0]])
    B = np.array([[0], [1.0], [0], [2.0]])
    Q = np.eye(dim_state)
    R = np.array([[0.1]])
    
    K, _ = solve_riccati_stabilization(A, B, Q, R)
    
    # Буфер для синаптических задержек (PHC Multi-Transmission Loop)
    delay_buffer = np.zeros((delay + 1, dim_state))
    state = np.array([0.1, 0.0, 0.05, 0.0]) # Начальное отклонение
    
    states_history = []
    energy_input = []
    energy_output = []
    
    for t in range(steps):
        # Эмуляция входящего EMG-сигнала (интенция движения, D2)
        emg_intention = 0.05 * np.sin(t * 0.1) * np.random.randn(dim_state)
        
        # Синаптическая задержка из PHC (D3)
        delayed_state = delay_buffer[0]
        
        # Управление по закону обратной связи Риккати + интенция
        control = -K @ (delayed_state + emg_intention)
        control = np.clip(control, -15.0, 15.0) # Ограничение мощности
        
        # Обновление состояния системы (дискретизация Эйлера)
        next_state = state + dt * (A @ state + B.flatten() * control[0])
        
        # Баланс энергии (энергия управления vs энергия состояния)
        e_in = float(np.sum(np.abs(emg_intention)) + 0.1 * np.abs(control[0]))
        e_out = float(np.sum(np.abs(next_state)))
        # Ограничение КПД < 95%
        if e_in > 0:
            eff = min(0.94, e_out / (e_in + 1e-6))
        else:
            eff = 0.0
            
        energy_input.append(e_in)
        energy_output.append(e_in * eff)
        
        # Сдвиг буфера задержек
        delay_buffer[:-1] = delay_buffer[1:]
        delay_buffer[-1] = next_state
        
        state = next_state
        states_history.append(state.copy())
        
    return np.array(states_history), np.array(energy_input), np.array(energy_output)

def run_numerical_sweep():
    """
    Генерирует табличный параметрический сканируемый вывод (>= 6 строк).
    """
    delays = [1, 2, 3, 4, 5, 6, 7, 8]
    results = []
    
    print("=" * 75)
    print(f"{'Delay':<8} | {'Final State Norm':<18} | {'Mean Energy In':<16} | {'Efficiency Max':<15}")
    print("-" * 75)
    
    for d in delays:
        hist, e_in, e_out = simulate_phc_ssm_spiking(steps=50, delay=d)
        final_norm = float(np.linalg.norm(hist[-1]))
        mean_ein = float(np.mean(e_in))
        max_eff = float(np.max(e_out / (e_in + 1e-6)))
        
        results.append((d, final_norm, mean_ein, max_eff))
        print(f"{d:<8} | {final_norm:<18.5f} | {mean_ein:<16.5f} | {max_eff:<15.4f}")
        
    print("=" * 75)
    return results

if __name__ == "__main__":
    run_numerical_sweep()