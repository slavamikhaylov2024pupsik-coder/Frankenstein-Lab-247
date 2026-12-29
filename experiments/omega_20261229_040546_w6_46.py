import numpy as np
from scipy.integrate import odeint

def model_system():
    # Параметры материала TaRhSn (на основе D1)
    S = 250e-6  # Seebeck coefficient (V/K)
    sigma = 1.2e5 # Electrical conductivity (S/m)
    kappa = 2.5   # Thermal conductivity (W/m*K)
    
    # Параметры деградации (на основе D3)
    degradation_rate_base = 0.05 # mg/s (базовая скорость окисления)
    heat_of_oxidation = 150.0    # J/mg (теплота окисления матрицы)
    
    # Временная сетка (секунды)
    t = np.linspace(0, 3600, 100)
    
    # Функция расчета эффективности и мощности
    def calculate_metrics(rate):
        delta_T = (rate * heat_of_oxidation) / (kappa * 0.01) # Упрощенный градиент на 1см
        power_output = (S**2 * sigma * delta_T) * 1e3 # Power in mW
        efficiency = (power_output / (rate * heat_of_oxidation)) * 100
        return delta_T, power_output, efficiency

    rates = np.linspace(0.01, 0.5, 6)
    results = []
    
    for r in rates:
        dT, P, eff = calculate_metrics(r)
        results.append({
            "Degradation_Rate_mg_s": round(r, 3),
            "Temp_Gradient_K": round(dT, 2),
            "Seebeck_S_uV_K": S * 1e6,
            "Power_Output_mW": round(P, 4),
            "EMG_Signal_SNR_dB": round(10 * np.log10(P * 100), 2),
            "System_Efficiency_Pct": round(eff, 2)
        })
    
    # Вывод таблицы
    print(f"{'Rate (mg/s)':<15} | {'dT (K)':<10} | {'S (uV/K)':<10} | {'Power (mW)':<12} | {'SNR (dB)':<10} | {'Eff (%)':<8}")
    print("-" * 85)
    for res in results:
        print(f"{res['Degradation_Rate_mg_s']:<15} | {res['Temp_Gradient_K']:<10} | {res['Seebeck_S_uV_K']:<10} | {res['Power_Output_mW']:<12} | {res['EMG_Signal_SNR_dB']:<10} | {res['System_Efficiency_Pct']:<8}")

if __name__ == "__main__":
    model_system()