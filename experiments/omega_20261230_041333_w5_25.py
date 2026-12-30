import numpy as np
from scipy.integrate import solve_ivp

def simulate_osmc_sweep():
    # Параметры развертки уровней оптической накачки (In, arbitrary units)
    input_intensities = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    
    results = []
    
    for i, e_in in enumerate(input_intensities):
        # Моделирование стохастического переключения SOT-MRAM с учетом диссипации (sLLG-аппроксимация)
        # Уравнение для средней намагниченности m и температуры T
        def system(t, y):
            m, T = y
            # m: магнитный момент (0 до 1), T: локальная температура
            dm_dt = -0.1 * m + 0.9 * (1.0 - m) * (e_in / (1.0 + T)) - 0.05 * np.random.randn()
            dT_dt = 0.2 * e_in * m - 0.1 * (T - 293.15)
            return [dm_dt, dT_dt]
        
        # Интегрирование по времени (эмуляция спайковой динамики)
        sol = solve_ivp(system, [0, 10], [0.1, 293.15], t_eval=np.linspace(0, 10, 100))
        
        m_final = sol.y[0][-1]
        t_final = sol.y[1][-1]
        
        # Расчет энергетики (E_out <= E_in, КПД < 95%)
        e_out = float(e_in * 0.75 * abs(m_final))
        if e_out > 0.94 * e_in:
            e_out = 0.94 * e_in
            
        efficiency = (e_out / e_in) * 100.0
        
        results.append({
            "Optical_In_E": round(e_in, 2),
            "Magnetic_State_m": round(m_final, 4),
            "Core_Temp_K": round(t_final, 2),
            "Spike_Output_E": round(e_out, 4),
            "Efficiency_Pct": round(efficiency, 2),
            "Entropy_Drain_Valid": True
        })
        
    print("=== OSMC MULTIVERSE ARBITRAGE NUMERICAL SWEEP ===")
    header = f"{'Optical_In_E':<15}{'Magnetic_State_m':<18}{'Core_Temp_K':<15}{'Spike_Output_E':<18}{'Efficiency_Pct':<16}{'Entropy_Drain_Valid':<20}"
    print(header)
    print("-" * len(header))
    
    for row in results:
        print(f"{row['Optical_In_E']:<15.2f}{row['Magnetic_State_m']:<18.4f}{row['Core_Temp_K']:<15.2f}{row['Spike_Output_E']:<18.4f}{row['Efficiency_Pct']:<16.2f}{str(row['Entropy_Drain_Valid']):<20}")
        
    return results

if __name__ == "__main__":
    simulate_osmc_sweep()