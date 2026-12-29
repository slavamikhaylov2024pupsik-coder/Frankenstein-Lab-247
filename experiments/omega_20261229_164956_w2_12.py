import numpy as np
from scipy.integrate import odeint

def simulate_cda_system():
    """
    Симуляция Хирального Деградационного Привода (CDA).
    Модель связывает скорость деградации (Power_in) с переменной жесткостью (K)
    и уровнем энергии в виртуальном баке (E_tank).
    """
    # Константы
    dt = 0.01  # Шаг времени (s)
    T_max = 10.0
    steps = int(T_max / dt)
    
    # Параметры системы
    M = 1.2    # Масса (kg)
    B = 5.0    # Демпфирование (N*s/m)
    eta = 0.85 # Эффективность преобразования деградации в энергию (Efficiency < 95%)
    
    # Начальные условия
    x = 0.0
    v = 0.0
    E_tank = 50.0 # Начальный запас энергии (J)
    
    results = []
    
    # Внешние условия: интенсивность деградации пластика (P_deg)
    # Имитируем переменное наличие загрязнителя
    def get_p_deg(t):
        return 20.0 * (1.0 + 0.5 * np.sin(2 * np.pi * 0.2 * t))

    for i in range(steps):
        t = i * dt
        P_deg = get_p_deg(t)
        
        # Дискретное управление жесткостью (D1: Variable Stiffness)
        # Если энергии мало, увеличиваем жесткость для пассивной стабильности
        # Если энергии много, уменьшаем для активного захвата
        K_d = 100.0 if E_tank < 20.0 else 20.0
        
        # Дискретный баланс энергии (Energy Tank Gating)
        # E_out = Сила * Скорость * dt
        F_act = -K_d * x - B * v
        P_out = abs(F_act * v)
        
        # Обновление бака энергии
        dE = (P_deg * eta - P_out) * dt
        E_tank_next = E_tank + dE
        
        # Условие стабильности: бак не может быть отрицательным
        if E_tank_next < 0:
            E_tank_next = 0
            F_act = 0 # Остановка привода
            
        # Уравнения движения (Euler-Cromer для стабильности)
        a = F_act / M
        v_next = v + a * dt
        x_next = x + v_next * dt
        
        # Сохранение данных для таблицы
        if i % (steps // 6) == 0:
            results.append([round(t, 2), round(P_deg, 2), round(E_tank, 2), round(K_d, 2), round(x, 4)])
            
        x, v, E_tank = x_next, v_next, E_tank_next

    # Вывод таблицы
    print(f"{'Time (s)':<10} | {'P_deg (W)':<10} | {'E_tank (J)':<12} | {'Stiff (N/m)':<12} | {'Pos (m)':<10}")
    print("-" * 65)
    for row in results:
        print(f"{row[0]:<10} | {row[1]:<10} | {row[2]:<12} | {row[3]:<12} | {row[4]:<10}")

if __name__ == "__main__":
    simulate_cda_system()