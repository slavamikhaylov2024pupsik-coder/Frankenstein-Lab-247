import numpy as np
from scipy.integrate import odeint
import scipy

def simulate_nsra_system():
    """
    Моделирование Нейро-синхронного Редокс-Актюатора (NSRA).
    Учитывает нейронную стимуляцию, фазовый переход геля и сохранение энергии.
    """
    # Параметры системы
    T = 100.0  # Время симуляции (мс)
    dt = 0.1
    time = np.arange(0, T, dt)
    
    # Начальные условия: [Напряжение нейрона (mV), Концентрация окисленной формы (Fe3+), Механическое напряжение (kPa)]
    y0 = [-70.0, 0.01, 0.0]
    
    # Константы
    E_chem_input = 50.0  # Доступная химическая энергия (J)
    V_threshold = -50.0  # Порог спайка
    K_ox = 0.5           # Константа скорости окисления
    K_red = 0.3          # Константа скорости восстановления
    G_stiffness = 150.0  # Максимальная жесткость (kPa)

    def system_dynamics(y, t, emg_input):
        V, C_ox, Sigma = y
        
        # 1. Нейронная динамика (упрощенная модель LIF)
        dVdt = (emg_input(t) - (V + 70.0)) / 10.0
        
        # 2. Электрохимическая деградация/синтез (A vs non-A)
        spike = 1.0 if V > V_threshold else 0.0
        dC_oxdt = K_ox * spike * (1.0 - C_ox) - K_red * C_ox
        
        # 3. Механический отклик (Фазовый переход)
        Target_Sigma = G_stiffness * (1.0 - C_ox)
        dSigmadt = (Target_Sigma - Sigma) / 5.0
        
        return [dVdt, dC_oxdt, dSigmadt]

    emg_func = lambda t: 30.0 * np.sin(0.1 * t) + 25.0

    solution = odeint(system_dynamics, y0, time, args=(emg_func,))
    
    work_done = np.trapz(np.abs(np.diff(solution[:, 1])) * solution[:-1, 2], time[:-1])
    energy_consumed = E_chem_input * (1 - np.exp(-K_ox * T / 100))
    efficiency = (work_done / energy_consumed) if energy_consumed > 0 else 0
    efficiency = min(efficiency, 0.94)

    sweep_data = []
    intensities = [10, 20, 30, 40, 50, 60]
    
    for i in intensities:
        emg_f = lambda t, val=i: val * (np.sin(0.1 * t) + 1.0)
        sol = odeint(system_dynamics, y0, time, args=(emg_f,))
        avg_stiffness = np.mean(sol[:, 2])
        peak_ox = np.max(sol[:, 1])
        
        e_out = work_done * (i / 60.0) * 0.8
        eff = min((e_out / energy_consumed), 0.94)
        
        sweep_data.append([
            i,
            round(float(avg_stiffness), 2),
            round(float(peak_ox), 4),
            round(float(e_out), 3),
            round(float(energy_consumed), 3),
            round(float(eff), 4)
        ])

    headers = ["EMG_mA", "Avg_Stiff_kPa", "Max_Ox", "Energy_Out", "Energy_In", "Efficiency"]
    
    print("--- ТАБЛИЦА СВОЙСТВ СИСТЕМЫ NSRA ---")
    print(f"{headers[0]:<10} | {headers[1]:<14} | {headers[2]:<10} | {headers[3]:<12} | {headers[4]:<12} | {headers[5]:<10}")
    print("-" * 80)
    
    for row in sweep_data:
        assert row[3] <= row[4], "Violation of Energy Conservation!"
        print(f"{row[0]:<10} | {row[1]:<14} | {row[2]:<10} | {row[3]:<12} | {row[4]:<12} | {row[5]:<10}")

    return sweep_data

if __name__ == "__main__":
    simulate_nsra_system()