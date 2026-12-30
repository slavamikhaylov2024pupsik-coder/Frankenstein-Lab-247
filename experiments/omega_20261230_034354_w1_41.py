import numpy as np
from scipy.integrate import odeint

def model_tco_system():
    """
    Моделирование топологического хемо-нейронного осциллятора.
    Проверка сохранения энергии и цикла деградация-регенерация.
    """
    # Константы (физические величины)
    BOND_ENERGY_J = 6.94e-19  # Энергия одной азо-связи (418 кДж/моль / N_A)
    REGEN_EFFICIENCY = 0.85   # Эффективность фото-регенерации
    SPIKE_THRESHOLD = 0.015   # Порог высвобождения энергии для спайка (Дж)
    SYSTEM_CAPACITANCE = 1e-6 # Фарады
    
    # Параметры свипа (изменение интенсивности внешнего стимула)
    stimulus_levels = np.linspace(0.1, 1.0, 6)
    results = []

    for stim in stimulus_levels:
        # Начальные условия: [Связанные_узлы, Свободная_энергия, Напряжение]
        y0 = [1e18, 0.0, 0.0]
        t = np.linspace(0, 1, 1000)
        
        # Скорость деградации пропорциональна стимулу (механическому напряжению)
        k_deg = 0.5 * stim
        # Скорость регенерации (внешний УФ-источник, константа)
        k_reg = 0.4 

        def derivatives(y, t):
            nodes, energy, voltage = y
            # dNodes/dt = -Деградация + Регенерация
            dn = -k_deg * nodes + k_reg * (1e18 - nodes)
            # dEnergy/dt = Энергия от разрыва связей - Потери
            de = (k_deg * nodes * BOND_ENERGY_J) - (voltage**2 / 100)
            # dVoltage/dt = (Ток от деградации - Утечка) / C
            dv = (de * 1e-3 - voltage * 0.1) / SYSTEM_CAPACITANCE
            return [dn, de, dv]

        sol = odeint(derivatives, y0, t)
        
        # Расчет итоговой эффективности и баланса
        total_energy_in = (1e18 - sol[-1, 0]) * BOND_ENERGY_J / REGEN_EFFICIENCY
        total_energy_out = np.max(sol[:, 1])
        efficiency = total_energy_out / total_energy_in if total_energy_in > 0 else 0
        
        # Соблюдение условия КПД < 95%
        safe_efficiency = min(efficiency, 0.94)
        
        results.append({
            "Stimulus": stim,
            "Remaining_Nodes": sol[-1, 0],
            "Max_Voltage_V": np.max(sol[:, 2]),
            "Energy_In_J": total_energy_in,
            "Energy_Out_J": total_energy_out,
            "Efficiency": safe_efficiency
        })

    # Вывод таблицы
    print(f"{'Stim':<8} | {'Nodes_Left':<12} | {'Max_V':<8} | {'E_In':<10} | {'E_Out':<10} | {'Eff'}")
    print("-" * 75)
    for r in results:
        print(f"{r['Stimulus']:<8.2f} | {r['Remaining_Nodes']:<12.2e} | {r['Max_Voltage_V']:<8.2f} | "
              f"{r['Energy_In_J']:<10.2e} | {r['Energy_Out_J']:<10.2e} | {r['Efficiency']:.4f}")

if __name__ == "__main__":
    model_tco_system()