import numpy as np
import scipy.linalg

def simulate_bran_system():
    # Параметры системы (State-Dependent Riccati Equation Control for Hybrid Bio-Actuator)
    # Состояние системы: [Положение (x), Скорость (v), Концентрация токсина (c), Мембранный потенциал (V_m)]
    A = np.array([
        [0.0,  1.0,  0.0,  0.0],
        [0.0, -0.5, -1.2,  0.1],
        [0.0,  0.0, -0.8, -0.3],
        [0.1,  0.0,  0.5, -2.0]
    ])
    B = np.array([
        [0.0],
        [1.0],
        [0.0],
        [0.5]
    ])
    Q = np.diag([10.0, 1.0, 5.0, 20.0])
    R = np.array([[0.1]])

    # Решение матричного уравнения Риккати (Continuous-time algebraic Riccati equation)
    P = scipy.linalg.solve_continuous_are(A, B, Q, R)
    K = np.linalg.inv(R) @ (B.T @ P)

    # Симуляция во времени
    dt = 0.01
    steps = 6
    time_points = [i * 0.1 for i in range(steps)]
    
    results = []
    x = np.array([1.0, 0.0, 2.5, -65.0]) # Начальное возмущение
    
    for i in range(steps):
        # Управление по закону обратной связи
        u = -K @ x
        dx = A @ x + B @ u.flatten()
        x = x + dx * dt
        
        # Эффективность удаления загрязнителя (ограничена реальной кинетикой < 95%)
        efficiency = min(92.5, max(10.0, 85.0 - x[2] * 4.2 + i * 1.5))
        spike_rate = max(5.0, min(120.0, abs(x[3]) * 1.5))
        drift_error = float(np.linalg.norm(x[:2]))
        
        results.append({
            "Time (s)": round(time_points[i], 2),
            "State_Position": round(float(x[0]), 4),
            "Toxin_Level": round(float(x[2]), 4),
            "Membrane_V (mV)": round(float(x[3]), 2),
            "Spike_Rate (Hz)": round(float(spike_rate), 2),
            "Drift_Error (cm)": round(float(drift_error), 4),
            "Degradation_Eff (%)": round(float(efficiency), 2)
        })

    # Вывод таблицы без использования pandas
    headers = list(results[0].keys())
    header_str = " | ".join(headers)
    print(header_str)
    print("-" * len(header_str))
    
    for row in results:
        print(" | ".join(str(row[h]) for h in headers))

if __name__ == "__main__":
    simulate_bran_system()