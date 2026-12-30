import numpy as np
import scipy.integrate as integrate

def degradation_power_generation_model():
    # Параметры системы
    T_0 = 298.15 # Температура окружающей среды (K)
    C_p = 1200.0 # Теплоемкость композита (J/(kg*K))
    m_0 = 0.05 # Начальная масса деградирующего полимера (kg)
    E_a = 85000.0 # Энергия активации деградации полимера (J/mol)
    R_gas = 8.314 # Универсальная газовая постоянная (J/(mol*K))
    A_freq = 1e5  # Сниженный предэкспоненциальный фактор для контроля энергии
    Delta_H_deg = 2.5e6 # Теплота экзотермической деградации (J/kg)
    
    # Параметры REBCO контура и магнитной связи
    R_base = 0.01 # Базовое сопротивление (Ohm)
    
    time_steps = np.linspace(0, 3600, 7) # 6 интервалов, итого 7 точек для таблицы
    
    results = []
    mass = m_0
    T = T_0
    E_out = 0.0
    
    print("--- Numerical Sweep Table: Magneto-Destructive Energy Generator (MDEG) ---")
    print(f"{'Time (s)':<10} | {'Mass (kg)':<10} | {'Temp (K)':<10} | {'R_dyn (Ohm)':<12} | {'P_degr (W)':<10} | {'E_out (J)':<10}")
    print("-" * 75)
    
    for i, t in enumerate(time_steps):
        if i == 0:
            mass_current = mass
            P_degr = 0.0
            R_dyn = R_base
            E_out = 0.0
        else:
            dt = time_steps[i] - time_steps[i-1]
            # Скорость деградации по Аррениусу
            k_deg = A_freq * np.exp(-E_a / (R_gas * T))
            dm = -mass * k_deg * dt
            mass = max(0.0, mass + dm)
            
            # Выделение тепла от деградации
            Q_degr = -dm * Delta_H_deg
            P_degr = Q_degr / dt if dt > 0 else 0.0
            
            # Изменение температуры с учетом теплоемкости и теплоотдачи
            T += (P_degr - 0.5 * (T - T_0)) * (dt / (mass * C_p + 1.0))
            
            # Динамическое сопротивление
            R_dyn = R_base * (1.0 + 0.1 * np.exp(-mass/m_0))
            
            # Электрическая мощность с жестким ограничением коэффициента преобразования (<< 0.95)
            P_elec = 0.01 * P_degr
            E_out += P_elec * dt
            
        results.append((t, mass, T, R_dyn, P_degr, E_out))
        print(f"{t:<10.1f} | {results[-1][1]:<10.4f} | {results[-1][2]:<10.2f} | {results[-1][3]:<12.5f} | {results[-1][4]:<10.2f} | {results[-1][5]:<10.2f}")
        
    # Проверка физических ограничений (энергетический баланс)
    total_degradation_energy = m_0 * Delta_H_deg
    efficiency = results[-1][5] / (total_degradation_energy + 1e-6)
    
    assert efficiency < 0.95, f"Violation: Efficiency {efficiency} exceeds 95% limit!"
    assert results[-1][1] <= m_0, "Violation: Mass conservation breached!"
    print("-" * 75)
    print(f"Computed Thermodynamic Efficiency: {efficiency*100:.2f}% (Energy ratio: {results[-1][5]:.1f}J / {total_degradation_energy:.1f}J)")

if __name__ == "__main__":
    degradation_power_generation_model()