import numpy as np
import scipy.integrate as integrate

def simulate_paraconsistent_cycle(temperatures, sn_concentrations):
    results = []
    # Константы материалов (Ge1-xSnx)
    k_boltzmann = 1.380649e-23
    for T in temperatures:
        for x in sn_concentrations:
            # Расчет тепловодности через uMLIP-подобную аппроксимацию с учетом деградации
            kappa_lattice = 45.0 / (1.0 + 12.0 * x * np.exp(-T / 300.0)) # W/(m*K)
            
            # Параметр одновременной жесткости и текучести (A and non-A)
            # Жесткость кристалла (модуль Юнга, ГПа)
            rigidity = 103.0 * (1.0 - x) + 40.0 * x
            # Текучесть (коэффициент диффузии вакансий/фононная вязкость, м^2/с)
            fluidity = 1e-12 * np.exp(T / 500.0) * (1.0 + 5.0 * x)
            
            # Скорость деградации решетки (Вт/м^3)
            degradation_power = 1.5e6 * x * (T / 300.0) * np.exp(-0.5 / (T * 8.617e-5))
            
            # Выходная электрическая энергия за счет акустического батлнека (КПД < 95%)
            e_in = degradation_power * 1e-6 # Нормализация к объему
            e_out = e_in * 0.42 * (1.0 - 0.05 * (T / 1000.0))
            if e_out > e_in * 0.95:
                e_out = e_in * 0.95
                
            results.append({
                "T_K": T,
                "Sn_fraction": x,
                "Rigidity_GPa": round(rigidity, 2),
                "Fluidity_m2s": f"{fluidity:.2e}",
                "Kappa_W_mK": round(kappa_lattice, 2),
                "Degr_Power_MWm3": round(degradation_power / 1e6, 4),
                "E_out_mW": round(e_out * 1000, 4)
            })
    return results

temps = [250.0, 300.0, 350.0, 400.0, 450.0, 500.0]
sn_fracs = [0.05, 0.10, 0.15]
sim_data = simulate_paraconsistent_cycle(temps, sn_fracs)

print("T(K) | Sn_x | Rigidity(GPa) | Fluidity(m^2/s) | Kappa(W/mK) | P_deg(MW/m^3) | E_out(mW)")
print("-" * 78)
for row in sim_data[:6]:
    print(f"{row['T_K']:<5} | {row['Sn_fraction']:<4} | {row['Rigidity_GPa']:<13} | {row['Fluidity_m2s']:<15} | {row['Kappa_W_mK']:<11} | {row['Degr_Power_MWm3']:<13} | {row['E_out_mW']}")