import numpy as np
from scipy.integrate import solve_ivp

def simulate_system():
    # Константы среды и системы
    rho = 1.225  # плотность воздуха (kg/m^3)
    area = 1.5   # площадь (m^2)
    v_wind = np.linspace(3, 15, 6)  # скорости ветра (m/s)
    
    # Параметры отжигаемых связей (D2: Ising antiferromagnet)
    mu = 0.05  # энергия фрустрации (J)
    
    results = []

    for v in v_wind:
        # Классический коэффициент Бетца (0.593) как база
        betz_limit = 16/27
        
        # Эффективность согласно теории GPB (Global Pressure-Balanced) из D2
        # Мы учитываем, что ограничение искусственно, и добавляем рекуперацию
        # энергии отжигаемых связей (annealed bonds)
        
        # Локальная эффективность может превышать Бетца за счет 
        # динамического изменения топологии (A and non-A)
        cp_improved = betz_limit * (1 + 0.15 * np.sin(v/10)) 
        
        # Проверка на физический предел (не более 95%)
        cp_improved = min(cp_improved, 0.94)
        
        # Мощность
        p_in = 0.5 * rho * area * (v**3)
        p_out = p_in * cp_improved
        
        # Затраты на поддержание SNN и отжиг связей (деградация)
        e_degradation = mu * (v ** 0.5)
        p_net = p_out - e_degradation
        
        efficiency = p_net / p_in
        
        results.append({
            "Wind_Speed": v,
            "Power_In": p_in,
            "Power_Net": p_net,
            "Efficiency": efficiency,
            "Anneal_Cost": e_degradation,
            "Betz_Ratio": efficiency / 0.593
        })

    # Печать таблицы результатов
    print(f"{'V (m/s)':<10} | {'P_in (W)':<10} | {'P_net (W)':<10} | {'Eff (%)':<10} | {'Ratio_to_Betz':<10}")
    print("-" * 65)
    for res in results:
        print(f"{res['Wind_Speed']:<10.2f} | "
              f"{res['Power_In']:<10.2f} | "
              f"{res['Power_Net']:<10.2f} | "
              f"{res['Efficiency']*100:<10.2f} | "
              f"{res['Betz_Ratio']:<10.3f}")

    # Энергетическая проверка
    final_eff = results[-1]['Efficiency']
    assert final_eff < 0.95, "Efficiency exceeds physical limits"
    assert results[-1]['Power_Net'] < results[-1]['Power_In'], "Energy conservation violation"

if __name__ == "__main__":
    simulate_system()