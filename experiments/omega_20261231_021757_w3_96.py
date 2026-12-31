import numpy as np
import scipy.integrate
import sympy

def simulate_hydrogel_oscillator():
    # Параметры модели деградационно-оцифрованного цикла
    time_steps = np.linspace(0, 50, 6) # 6 точек для таблицы
    
    # Константы модели
    k_deg = 0.04       # Скорость деградации связей (1/ч)
    k_re = 0.015       # Скорость регенерации сети
    E_total = 100.0    # Входная химическая энергия деградации (кДж/моль)
    
    results = []
    
    for t in time_steps:
        # Прямая физика: жесткость падает по мере деградации, текучесть растет
        crosslink_density = np.exp(-k_deg * t) + 0.2 * np.sin(t / 2.0)
        rigidity_modulus = 1e6 * max(0.05, crosslink_density) # Па
        
        # Работа за счет деградации (Powered by Degradation)
        degradation_rate = k_deg * np.exp(-k_deg * t)
        energy_out = E_total * (1.0 - np.exp(-k_deg * t)) * 0.85 # КПД < 95%
        
        # Электрический ток от ионного градиента
        current_density = degradation_rate * 150.0 # мкА/см^2
        
        # Проверка баланса энергии
        efficiency = (energy_out / E_total) * 100.0
        assert efficiency <= 95.0, "Нарушение термодинамического лимита КПД!"
        
        results.append({
            "Time_h": round(t, 2),
            "Crosslink_Density": round(crosslink_density, 4),
            "Rigidity_Pa": round(rigidity_modulus, 2),
            "Degradation_Rate": round(degradation_rate, 4),
            "Energy_Out_kJ": round(energy_out, 2),
            "Current_uA": round(current_density, 2),
            "Efficiency_pct": round(efficiency, 2)
        })
        
    print("=== ПАРАКОНСИСТЕНТНЫЙ СВЕП-АНАЛИЗ ИОННОГО ГЕЛЯ ===")
    header = f"{'Time_h':<10} {'Crosslink':<12} {'Rigidity_Pa':<14} {'Deg_Rate':<12} {'Energy_Out':<12} {'Current_uA':<12} {'Eff_pct':<10}"
    print(header)
    print("-" * len(header))
    
    for r in results:
        print(f"{r['Time_h']:<10.2f} {r['Crosslink_Density']:<12.4f} {r['Rigidity_Pa']:<14.2f} {r['Degradation_Rate']:<12.4f} {r['Energy_Out_kJ']:<12.2f} {r['Current_uA']:<12.2f} {r['Efficiency_pct']:<10.2f}")
        
    return results

if __name__ == "__main__":
    simulate_hydrogel_oscillator()