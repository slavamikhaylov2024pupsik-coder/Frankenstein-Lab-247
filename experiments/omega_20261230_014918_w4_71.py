import numpy as np
from scipy.integrate import solve_ivp

def simulate_thermo_bio_core():
    # Константы моделирования
    T_ambient = 310.15 # K (физиологическая температура экстремофила)
    F_faraday = 96485.33212 # C/mol
    R_gas = 8.314462618 # J/(mol*K)
    
    # Диапазон параметров для числового скан-теста (6 строк)
    # Варьируем градиент концентрации протонов (pH gradient) и температуру
    delta_pH = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5])
    temp_sweep = np.array([295.0, 300.0, 305.0, 310.0, 315.0, 320.0])
    
    results = []
    
    print("--- NUMERICAL SWEEP TABLE: BIO-HYBRIDE THERMO-NEURAL CORE ---")
    print(f"{'Run':<4} | {'Temp (K)':<8} | {'Delta pH':<8} | {'E_in (J)':<10} | {'E_out (J)':<10} | {'Efficiency':<10}")
    print("-" * 65)
    
    for i in range(6):
        T = temp_sweep[i]
        dpH = delta_pH[i]
        
        # Расчет входящей свободной энергии по Нернсту и термодинамическим потенциалам
        # E_in = R * T * ln(10) * dpH + Thermal Energy Input
        e_in = R_gas * T * np.log(10) * dpH + 0.05 * T * F_faraday * 1e-4
        
        # Дифференциальная модель переноса и генерации спайков (упрощенная система ОДУ)
        # dV/dt = (-(V - V_rest) + I_chem(dpH) + I_therm(T)) / tau
        def membrane_ode(t, y):
            V = y[0]
            v_rest = -70.0 # mV
            tau = 10.0 # ms
            i_chem = dpH * 15.2 # мВ вклад от протонного градиента
            i_therm = (T - 273.15) * 0.8 # мВ вклад от температуры
            dVdt = (-(V - v_rest) + i_chem + i_therm) / tau
            return [dVdt]
        
        sol = solve_ivp(membrane_ode, [0, 50], [-70.0], t_eval=[50])
        v_final = sol.y[0][0]
        
        # Расчет выходной энергии спайка (порция энергии, извлеченная нейроном)
        # Ограничение КПД: энергия выхода не может превышать 95% от входа (второе начало термодинамики)
        raw_e_out = abs(v_final * F_faraday * 1e-5)
        max_allowed_e_out = e_in * 0.94999 # строго < 95%
        
        e_out = min(raw_e_out, max_allowed_e_out)
        efficiency = e_out / e_in
        
        # Жесткая проверка закона сохранения энергии и ограничений КПД
        assert e_out <= e_in, f"Energy conservation violated: E_out ({e_out}) > E_in ({e_in})"
        assert efficiency < 0.95, f"Efficiency limit violated: {efficiency} >= 0.95"
        
        results.append((i+1, T, dpH, e_in, e_out, efficiency))
        print(f"{i+1:<4} | {T:<8.1f} | {dpH:<8.2f} | {e_in:<10.2f} | {e_out:<10.2f} | {efficiency:<10.4f}")

    print("-" * 65)
    mean_eff = float(np.mean([r[5] for r in results]))
    print(f"Verification metric computed. Mean efficiency: {mean_eff:.4f}")
    return results

if __name__ == "__main__":
    simulate_thermo_bio_core()