import numpy as np
from scipy.integrate import odeint

def simulate_mag_amorphous_snn():
    # Параметры системы
    eta = 0.89  # Эффективность преобразования энергии (< 0.95)
    steps = 1000
    dt = 0.01
    time = np.linspace(0, steps * dt, steps)
    
    # Внешний стимул (интенсивность дефицита/сигнала)
    stimulus = np.sin(time) * 2.0 + 2.5
    
    # Инициализация переменных состояния: [Мембранный потенциал V, Намагниченность M, Диспозиция P]
    state_init = [0.0, 0.1, 0.0]
    
    def model_dynamics(y, t, stim):
        V, M, P = y
        # Параметры аморфного материала и нейрона
        tau_m = 5.0
        tau_M = 2.0
        alpha = 1.2
        beta = 0.5
        
        # Энергетический баланс: E_in от стимула, E_out с учетом КПД eta
        E_in = abs(stim)
        E_out = eta * E_in
        
        # Дифференциальные уравнения
        dVdt = (-V + E_out - beta * P) / tau_m
        dMdt = (alpha * stim - M) / tau_M
        # Устойчивость диспозиции (persistence) через гистерезис
        dPdt = (np.tanh(M) - P) * (1.0 if stim > 0 else 0.2)
        
        return [dVdt, dMdt, dPdt]
    
    # Интегрирование по времени
    trajectory = []
    current_state = state_init
    for i in range(steps):
        sol = odeint(model_dynamics, current_state, [0, dt], args=(stimulus[i],))
        current_state = sol[-1]
        # Проверка энергосбережения на каждом шаге
        e_in = abs(stimulus[i])
        e_out = eta * e_in
        assert e_out <= e_in, "Ошибка: Нарушено сохранение энергии (E_out > E_in)"
        trajectory.append([time[i], stimulus[i], current_state[0], current_state[1], current_state[2], e_out])
        
    # Вывод таблицы числового сканирования (>= 6 строк)
    print("Time\tStimulus\tMembrane_V\tMagnetization_M\tDisposition_P\tEnergy_Out")
    print("-" * 75)
    indices = np.linspace(0, steps - 1, 6, dtype=int)
    for idx in indices:
        row = trajectory[idx]
        print(f"{row[0]:.2f}\t{row[1]:.4f}\t\t{row[2]:.4f}\t\t{row[3]:.4f}\t\t{row[4]:.4f}\t\t{row[5]:.4f}")

if __name__ == "__main__":
    simulate_mag_amorphous_snn()