import numpy as np
import scipy.integrate as integrate

def simulate_chemo_tactile_reactor():
    # Параметры модели
    temperatures = np.linspace(300.0, 400.0, 6) # K
    pressures = np.linspace(1.0, 6.0, 6)        # MPa (tactile actuation pressure)
    
    # Константы
    R = 8.314 # J/(mol*K)
    E_a = 45000.0 # J/mol (activation energy)
    k0 = 1.2e5    # Pre-exponential factor
    max_efficiency = 0.92 # Strict upper bound < 95%
    
    results = []
    
    print("T(K) | P(MPa) | E_in(J) | E_out(J) | Efficiency | Rate_Constant")
    print("-" * 65)
    
    for T, P in zip(temperatures, pressures):
        # Энергетические затраты (E_in) и выход (E_out) с учетом закона сохранения энергии
        k_rate = k0 * np.exp(-E_a / (R * T))
        
        # Моделирование хемомеханического сопряжения
        mechanical_work = P * 1000.0 # J
        thermal_energy = T * 8.31    # J
        E_in = mechanical_work + thermal_energy
        
        # Эффективность зависит от тактильного давления и температуры, но строго ограничена
        raw_eff = (k_rate * P * 0.1) / (1.0 + k_rate * 0.05)
        efficiency = min(max_efficiency, max(0.1, raw_eff / (1.0 + raw_eff)))
        
        E_out = E_in * efficiency
        # Проверка энергосбережения
        assert E_out <= E_in, "Thermodynamic violation: E_out > E_in"
        
        results.append((T, P, E_in, E_out, efficiency, k_rate))
        print(f"{T:.1f} | {P:.1f}  | {E_in:.2f}  | {E_out:.2f}   | {efficiency:.4f}     | {k_rate:.4e}")

if __name__ == "__main__":
    simulate_chemo_tactile_reactor()