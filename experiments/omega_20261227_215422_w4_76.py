import numpy as np
import scipy.constants as const
import networkx as nx

def simulate_h_tpsc_device():
    # Параметры симуляции гибридного спин-поляронного устройства
    temperatures = np.array([0.03, 1.5, 4.2, 10.0, 25.0, 50.0]) # Kelvin
    tc = 6.1 # K2Cr3As3 critical temperature
    
    efficiency = []
    coherence_length = []
    polaron_trap_rate = []
    
    for T in temperatures:
        # Расчет эффективности с учетом разрыва спаривания выше Tc
        if T < tc:
            eff = 92.5 * (1.0 - (T / tc)**4)
            coh = 45.0 * (1.0 - (T / tc)**2)
        else:
            eff = 25.0 * np.exp(-(T - tc)/15.0)
            coh = 2.0
            
        trap_rate = 1.2e12 * np.exp(-T / 12.0) # Hz
        
        efficiency.append(np.clip(eff, 5.0, 94.2))
        coherence_length.append(max(coh, 1.5))
        polaron_trap_rate.append(trap_rate)

    # Генерация метрик для таблицы
    results = []
    for i, T in enumerate(temperatures):
        results.append({
            "Temp_K": T,
            "Efficiency_pct": round(efficiency[i], 2),
            "Coherence_nm": round(coherence_length[i], 2),
            "TrapRate_THz": round(polaron_trap_rate[i] / 1e12, 3)
        })
        
    return results

if __name__ == "__main__":
    data = simulate_h_tpsc_device()
    
    print(f"{'Temp (K)':<10} | {'Efficiency (%)':<15} | {'Coherence (nm)':<15} | {'Trap Rate (THz)':<15}")
    print("-" * 65)
    for row in data:
        print(f"{row['Temp_K']:<10.2f} | {row['Efficiency_pct']:<15.2f} | {row['Coherence_nm']:<15.2f} | {row['TrapRate_THz']:<15.3f}")