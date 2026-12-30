import numpy as np
from scipy.integrate import odeint

def simulate_artifact_dynamics():
    """
    Симуляция адаптивного отклика нейро-полимерного бастиона.
    Модель объединяет предсказательную модель мира (WAM) и 
    механику полимерной сетки (D2 + D3).
    """
    
    # Параметры системы (Физические константы)
    E_max = 2.5e9  # Па (Максимальный модуль Юнга, армированная сталь/бетон D1)
    E_min = 0.05e9 # Па (Минимальный модуль, мягкий робот D3)
    eta = 0.88     # Эффективность рекуперации энергии ( < 0.95 )
    dt = 0.001     # Шаг времени (с)
    
    # Инициализация данных для таблицы (6 строк)
    results = []
    
    # SMILES компонента: O=C(NC1=CC=C(CC2=CC=C(NC(=O)OCCCC)C=C2)C=C1)O
    
    def world_action_model(state, t, impulse_force):
        # state: [displacement, velocity, neural_activation]
        x, v, a = state
        
        # Динамическая жесткость на основе нейронной активации (WAM)
        k_eff = E_min + (E_max - E_min) * a
        
        # Уравнение движения (Масса-Пружина-Демпфер)
        # m*a + c*v + k*x = F_ext
        m = 10.0  # кг
        c = 50.0  # Демпфирование
        
        dxdt = v
        dvdt = (impulse_force(t) - c*v - k_eff*x) / m
        
        # Нейронная активация (WAM-прогноз): стремится минимизировать деформацию
        # Предсказательная коррекция на основе ReCAST-WAM
        target_a = np.clip(np.abs(x) * 100, 0, 1)
        dadt = (target_a - a) / 0.01  # Быстрая реакция
        
        return [dxdt, dvdt, dadt]

    # Симуляция 6 различных сценариев нагрузки
    forces = [1000, 5000, 10000, 25000, 50000, 100000] # Ньютоны
    
    for F_peak in forces:
        def force_func(t):
            return F_peak if 0.05 < t < 0.1 else 0.0
            
        t_span = np.linspace(0, 0.5, 500)
        initial_state = [0.0, 0.0, 0.0]
        
        solution = odeint(world_action_model, initial_state, t_span, args=(force_func,))
        
        max_disp = np.max(np.abs(solution[:, 0]))
        max_act = np.max(solution[:, 2])
        
        # Энергетический баланс
        e_in = F_peak * max_disp
        e_out = e_in * eta * (1.0 - (max_act * 0.05)) # Энергия на выходе с учетом затрат на нейроны
        
        results.append({
            "Force_N": F_peak,
            "Max_Disp_mm": round(max_disp * 1000, 3),
            "WAM_Activation": round(max_act, 4),
            "E_in_J": round(e_in, 2),
            "E_out_J": round(e_out, 2),
            "Efficiency": round(e_out / e_in if e_in > 0 else 0, 3)
        })

    # Вывод таблицы
    header = "Force (N) | Disp (mm) | WAM Act | E_in (J) | E_out (J) | Efficiency"
    print(header)
    print("-" * len(header))
    for r in results:
        print(f"{r['Force_N']:<10} | {r['Max_Disp_mm']:<9} | {r['WAM_Activation']:<7} | {r['E_in_J']:<8} | {r['E_out_J']:<9} | {r['Efficiency']}")

if __name__ == "__main__":
    simulate_artifact_dynamics()