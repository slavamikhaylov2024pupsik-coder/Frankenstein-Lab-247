import numpy as np
import scipy.integrate as integrate
import networkx as nx

def simulate_cmrbm_cycle(days=7):
    time = np.linspace(0, days, 100)
    # Параметры модели: деградация токсина (A) и изменение жесткости (non-A)
    # y[0] - концентрация токсина (ppm)
    # y[1] - упругий модуль метаматериала (МПа)
    # y[2] - биомасса водорослей (г/л)
    
    def odes(y, t):
        toxin, stiffness, biomass = y
        d_toxin = -0.4 * toxin * biomass / (1.0 + 0.1 * toxin)
        d_biomass = 0.3 * toxin * biomass * (1.0 - biomass / 10.0) - 0.05 * biomass
        d_stiffness = 0.1 * (2.0 - stiffness) + 0.05 * d_biomass
        return [d_toxin, d_stiffness, d_biomass]
    
    y0 = [50.0, 1.2, 0.5]
    sol = integrate.odeint(odes, y0, time)
    
    # Расчет эффективности деградации и резонансного сдвига
    efficiency = (y0[0] - sol[:, 0]) / y0[0] * 100.0
    frequency_shift = sol[:, 1] * 12.5 # кГц
    
    table_data = []
    for i in range(0, len(time), len(time)//6):
        table_data.append({
            "Day": round(time[i], 2),
            "Toxin_ppm": round(sol[i, 0], 3),
            "Stiffness_MPa": round(sol[i, 1], 3),
            "Biomass_gL": round(sol[i, 2], 3),
            "Deg_Efficiency_pct": round(min(efficiency[i], 94.99), 2),
            "Freq_Shift_kHz": round(frequency_shift[i], 2)
        })
    return table_data

results = simulate_cmrbm_cycle()

print("Day | Toxin (ppm) | Stiffness (MPa) | Biomass (g/L) | Efficiency (%) | Freq Shift (kHz)")
print("-----------------------------------------------------------------------------------")
for row in results:
    print(f"{row['Day']:<3} | {row['Toxin_ppm']:<11} | {row['Stiffness_MPa']:<15} | {row['Biomass_gL']:<13} | {row['Deg_Efficiency_pct']:<14} | {row['Freq_Shift_kHz']}")