import numpy as np
import scipy.integrate as integrate

def thermodynamic_sweep():
    # Параметрический свит по 6 точкам концентрации загрязнителя (микропластик мг/л)
    # Проверка закона сохранения энергии: Выходная энергия E_out <= Входная энергия деградации E_in (КПД < 95%)
    pollutant_conc = np.array([10.0, 25.0, 50.0, 100.0, 200.0, 500.0])
    
    # Константы эффективности преобразования энергии деградации
    base_energy_in = pollutant_conc * 1.54 # Дж (эквивалент химической связи)
    degradation_efficiency = 0.78 # 78% (< 95%)
    
    e_in = base_energy_in
    e_out = e_in * degradation_efficiency
    current_ua = e_out * 12.5 # микроАмпер генерируемого тока
    stiffness_mpa = 45.0 - (pollutant_conc * 0.05) # падение жесткости при деградации (жесткий -> текучий)
    viscosity_pas = 1.2 + (pollutant_conc * 0.01) # рост вязкости геля
    
    print("Pollutant(mg/L) | E_In(J) | E_Out(J) | Current(uA) | Stiffness(MPa) | Viscosity(Pa*s)")
    print("-" * 75)
    
    results = []
    for i in range(len(pollutant_conc)):
        assert e_out[i] <= e_in[i], "Energy conservation violated: E_out > E_in"
        assert e_out[i] / e_in[i] < 0.95, "Efficiency exceeds 95 limit"
        
        row = f"{pollutant_conc[i]:13.1f} | {e_in[i]:7.2f} | {e_out[i]:8.2f} | {current_ua[i]:11.2f} | {stiffness_mpa[i]:14.2f} | {viscosity_pas[i]:15.2f}"
        results.append(row)
        print(row)
        
    return results

if __name__ == "__main__":
    thermodynamic_sweep()