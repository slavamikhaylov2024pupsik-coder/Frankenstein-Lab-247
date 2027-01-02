import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx

def run_ape_simulation():
    # Параметры модели деградационно-регенеративного цикла (APE)
    # E_activation (kJ/mol), Pre-exponential, Thermal capacitance, Seebeck coeff, etc.
    
    def ape_system(t, y):
        # y[0]: Концентрация полимера (целостность структуры, от 0 до 1) -> Жесткость
        # y[1]: Локальная температура T (K)
        # y[2]: Накопленная электрическая энергия (J)
        
        poly_integrity = y[0]
        temp = y[1]
        energy = y[2]
        
        # Защита от выхода за физические границы
        poly_integrity = np.clip(poly_integrity, 0.001, 1.0)
        
        # Константа скорости деградации по Аррениусу (деградация питает систему)
        R_gas = 8.314
        E_act = 45000.0 # J/mol
        k_deg = 1e-4 * np.exp(-E_act / (R_gas * temp))
        
        # Скорость регенерации (зависит от накопленной энергии обратной связи)
        k_reg = 2e-5 * (energy / (1.0 + energy))
        
        # Баланс целостности (A и не-A одновременно: разрушение и созидание)
        d_poly = k_reg - (k_deg * poly_integrity)
        
        # Тепловой баланс: деградация экзотермична, тепло уходит через фононный проводник
        # Теплопроводность зависит от целостности (дефекты снижают теплопроводность)
        thermal_cond = 50.0 * poly_integrity + 10.0 * (1.0 - poly_integrity)
        ambient_temp = 300.0
        
        heat_generated = k_deg * poly_integrity * 120000.0 # Дж/моль выделения
        heat_dissipated = thermal_cond * (temp - ambient_temp) * 0.01
        
        dt_dt = (heat_generated - heat_dissipated) / 500.0 # 500 Дж/K теплоемкость системы
        
        # Термоэлектрическая генерация энергии (Эффект Зеебека)
        seebeck_coeff = 250e-6 # В/K
        delta_T = abs(temp - ambient_temp)
        power_out = seebeck_coeff * delta_T * (1.0 - poly_integrity) * 0.1
        
        # Ограничение КПД (не нарушаем законы термодинамики)
        max_possible_power = heat_generated * 0.15
        actual_power = min(power_out, max_possible_power)
        
        dE_dt = actual_power
        
        return [d_poly, dt_dt, dE_dt]

    # Начальные условия
    y0 = [1.0, 300.0, 0.0]
    t_span = (0.0, 5000.0)
    t_eval = np.linspace(t_span[0], t_span[1], 7) # Ровно 7 точек для построения таблицы (не менее 6)
    
    sol = solve_ivp(ape_system, t_span, y0, t_eval=t_eval, method='RK45')
    
    print("=== AUTOLYTIC PHONON ENGINE (APE) NUMERICAL SWEEP ===" )
    print(f"{'Time (s)':<12} | {'Integrity':<12} | {'Temp (K)':<12} | {'Energy (J)':<12}")
    print("-" * 56)
    
    results = []
    for i in range(len(sol.t)):
        t_val = sol.t[i]
        integ = sol.y[0][i]
        temp = sol.y[1][i]
        eng = sol.y[2][i]
        results.append((t_val, integ, temp, eng))
        print(f"{t_val:<12.1f} | {integ:<12.4f} | {temp:<12.2f} | {eng:<12.4f}")
        
    return results

if __name__ == "__main__":
    run_ape_simulation()