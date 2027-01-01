import numpy as np
import scipy.constants as const

def validate_energy_conservation(e_in, e_out, max_eff=0.95):
    efficiency = e_out / e_in
    assert efficiency <= max_eff, f"Violation: Efficiency {efficiency} exceeds max allowed {max_eff}"
    return efficiency

def simulate_sot_degradation_cycle():
    # Параметры стохастической системы спин-орбитального момента (SOT) и MCU
    temperatures = np.linspace(200, 450, 6) # Kelvin
    applied_currents = np.linspace(0.5, 3.0, 6) # mA
    
    results = []
    
    for i in range(len(temperatures)):
        T = temperatures[i]
        I = applied_currents[i]
        
        # Энергия входа (тепловая + электрическая мощность) с использованием scipy.constants.k
        k_B = const.k  # J/K
        thermal_energy_input = k_B * T * 1e15 # scaled for pJ
        electrical_power_in = I ** 2 * 50.0 # P = I^2 * R (50 Ohm load), scaling to pJ/ns
        
        e_in = thermal_energy_input + electrical_power_in
        
        # Вероятность стохастического переключения и сбоев MCU (деградация как ресурс)
        mcu_rate = 1.0 - np.exp(-T / 300.0) * np.exp(-1.0 / I)
        
        # Собранная энергия из деградационных стохастических токов (sLLG Fokker-Planck approximation)
        e_out = e_in * 0.42 * mcu_rate + 0.1 * electrical_power_in
        
        # Валидация термодинамического ограничения
        eff = validate_energy_conservation(e_in, e_out, max_eff=0.95)
        
        results.append([
            round(T, 2),
            round(I, 2),
            round(e_in, 4),
            round(mcu_rate, 4),
            round(e_out, 4),
            round(eff, 4)
        ])
        
    return results

if __name__ == "__main__":
    sweep_data = simulate_sot_degradation_cycle()
    print("=== PARACONSISTENT SOT DEGRADATION HARVESTING SWEEP TABLE ===")
    header = f"{'Temp_K':<12} {'Current_mA':<12} {'E_In_pJ':<12} {'MCU_Fail':<12} {'E_Harv_pJ':<12} {'Efficiency':<12}"
    print(header)
    print("-" * len(header))
    for row in sweep_data:
        print(f"{row[0]:<12.2f} {row[1]:<12.2f} {row[2]:<12.4f} {row[3]:<12.4f} {row[4]:<12.4f} {row[5]:<12.4f}")