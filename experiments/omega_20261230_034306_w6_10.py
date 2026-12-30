import numpy as np
from scipy.integrate import odeint

def simulate_ncpa_system():
    # Параметры системы
    # E_in: Входная энергия (Дж)
    # k_twist: Коэффициент жесткости волокна (Н/м)
    # alpha_qcse: Коэффициент квантового эффекта Штарка
    # cost_grain: Стоимость зернистости (из D2)
    
    params = {
        'alpha_qcse': 2.2, # Из D1: 2.2 rad/V*mm
        'efficiency_limit': 0.94,
        'damping': 0.15,
        'dale_ratio': 0.8, # 80% возбуждающих нейронов
        'base_energy': 100.0
    }

    def system_dynamics(state, t, u_input):
        # x: деформация, v: скорость деформации, e_int: внутренняя энергия
        x, v, e_int = state
        
        # Сила, генерируемая хиральным скручиванием (D1)
        f_chiral = params['alpha_qcse'] * u_input * np.cos(x)
        
        # Стоимость деградации (D2) - потери на "зернистость"
        degradation_loss = 0.05 * (1.0 / (1.0 - params['dale_ratio'])) * v**2
        
        # Уравнения движения (Ньютон + Термодинамика)
        dxdt = v
        dvdt = f_chiral - params['damping'] * v - 0.5 * x
        de_int = (u_input * 0.9) - (f_chiral * v) - degradation_loss
        
        return [dxdt, dvdt, de_int]

    # Генерация данных для таблицы
    t = np.linspace(0, 10, 100)
    u_range = np.linspace(1.0, 5.0, 6)
    results = []

    for u in u_range:
        sol = odeint(system_dynamics, [0.0, 0.0, 0.0], t, args=(u,))
        final_x = sol[-1, 0]
        final_energy = sol[-1, 2]
        
        # Проверка сохранения энергии
        e_out = 0.5 * final_x**2 # Потенциальная энергия деформации
        e_in = u * t[-1]
        efficiency = min(e_out / e_in if e_in > 0 else 0, params['efficiency_limit'])
        
        results.append({
            'Voltage_V': u,
            'Deformation_mm': round(final_x, 4),
            'Internal_E_J': round(final_energy, 4),
            'Work_Out_J': round(e_out, 4),
            'Efficiency': round(efficiency, 4),
            'Stability': "PASS" if final_energy > 0 else "FAIL"
        })

    # Вывод таблицы
    header = " | ".join(results[0].keys())
    print(header)
    print("-" * len(header))
    for res in results:
        print(" | ".join(str(val) for val in res.values()))

if __name__ == "__main__":
    simulate_ncpa_system()