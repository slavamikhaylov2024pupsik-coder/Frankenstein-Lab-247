import numpy as np

def run_multiverse_simulation():
    # Параметры моделирования
    steps = 6
    dt = 0.01
    
    # Инициализация переменных состояния системы (Kalman-Snake-Actuator)
    # Состояние: [положение цели, скорость цели, деформация привода]
    state = np.array([0.0, 1.0, 0.0])
    
    # Матрица перехода состояния (A) и измерения (H)
    A = np.array([[1.0, dt, 0.0],
                  [0.0, 1.0, 0.0],
                  [0.0, 0.0, 0.95]])
    
    # Коковариация шума процесса и измерения
    P = np.eye(3) * 0.1
    Q = np.eye(3) * 0.01
    R = np.array([[0.05]])
    
    # Энергетические параметры (соблюдение закона сохранения энергии E_out <= E_in)
    efficiency = 0.82 # < 0.95
    
    print("Step | Target Pos | Estimated Pos | E_input (J) | E_output (J) | Efficiency")
    print("-" * 65)
    
    results = []
    
    for t in range(steps):
        # Имитация динамики реального мира (движение цели)
        true_target_pos = np.sin(t * 0.5) * 2.0
        measurement = np.array([[true_target_pos + np.random.normal(0, 0.1)]])
        
        # 1. Предсказание (Kalman Predict)
        state = A @ state
        P = A @ P @ A.T + Q
        
        # 2. Обновление (Kalman Update)
        H = np.array([[1.0, 0.0, -1.0]]) # Связь цели и привода
        y = measurement - (H @ state)
        S = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S)
        state = state + (K @ y).flatten()
        P = (np.eye(3) - K @ H) @ P
        
        # 3. Энергетический расчет
        # Входная энергия подаваемая на мягкий привод (например, химическая/электрическая)
        e_in = float(np.abs(state[2]) * 15.0 + 5.0)
        # Выходная полезная работа (преодоление сопротивления среды)
        e_out = float(e_in * efficiency * (1.0 - 0.05 * t))
        
        # Жесткое ограничение: E_out не может превышать E_in
        if e_out > e_in:
            e_out = e_in * 0.9
            
        current_eff = e_out / e_in
        
        results.append((t, true_target_pos, state[0], e_in, e_out, current_eff))
        print(f"{t:4d} | {true_target_pos:10.4f} | {state[0]:13.4f} | {e_in:11.4f} | {e_out:12.4f} | {current_eff:10.2f}")

    return results

if __name__ == "__main__":
    run_multiverse_simulation()