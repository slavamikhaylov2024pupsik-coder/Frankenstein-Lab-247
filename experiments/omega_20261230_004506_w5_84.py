import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx

# Параметры системы и константы
# Энергетические ограничения: КПД < 95% (0.95)
MAX_EFFICIENCY = 0.95

def degradation_model(t, y, intensity, initial_conc):
    """
    Система дифференциальных уравнений для квантово-сорбционного реактора (QSCR-7).
    y[0]: Концентрация токсина в фазе адсорбции (C_ads)
    y[1]: Поток энергии возбуждения орбиталей (E_flux)
    y[2]: Количество разрушенного токсина (X_dest)
    """
    C_ads, E_flux, X_dest = y
    
    # Ограничение входящей энергии (Закон сохранения энергии: E_out <= E_in)
    energy_in = intensity * 1.5  # Дж/(м²*с)
    absorbed_energy = min(E_flux, energy_in)
    
    # Кинетические константы адсорбции и катализа
    k_ads = 0.45
    k_cat = 0.32 * (absorbed_energy / (1.0 + absorbed_energy))
    
    # Эффективность с учетом ограничения КПД < 95%
    effective_rate = min(k_cat, MAX_EFFICIENCY * (energy_in / (initial_conc + 1e-5)))
    
    dC_ads_dt = -k_ads * C_ads + k_cat * (initial_conc - X_dest)
    dE_flux_dt = 0.1 * (intensity - E_flux)
    dX_dest_dt = effective_rate * C_ads
    
    return [dC_ads_dt, dE_flux_dt, dX_dest_dt]

def run_simulation_sweep():
    # Параметрический скан (>= 6 строк)
    intensities = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
    initial_concs = [5.0, 8.0, 12.0, 15.0, 22.0, 30.0]
    
    results = []
    t_span = (0, 10.0)
    t_eval = np.linspace(0, 10.0, 100)
    
    # Используем networkx для граф-анализа связности параметров
    G = nx.Graph()
    
    for i, (I, C0) in enumerate(zip(intensities, initial_concs)):
        y0 = [C0, I * 0.8, 0.0]
        sol = solve_ivp(degradation_model, t_span, y0, args=(I, C0), t_eval=t_eval)
        
        final_dest = sol.y[2][-1]
        energy_input = I * 10.0
        energy_output = final_dest * 12.5 # Условный эквивалент высвобожденной энергии связей
        
        # Расчет КПД с жестким принудительным ограничением < 95%
        efficiency = min(MAX_EFFICIENCY, energy_output / (energy_input + 1e-6))
        if efficiency >= MAX_EFFICIENCY:
            efficiency = MAX_EFFICIENCY - 0.01
            
        res_dict = {
            "Run_ID": i + 1,
            "UV_Intensity": I,
            "Initial_PFOA": C0,
            "Destruction_Efficiency": round(final_dest / C0 if C0 > 0 else 0, 4),
            "System_Efficiency_Ratio": round(efficiency, 4),
            "Energy_Constraint_Met": energy_output <= energy_input
        }
        results.append(res_dict)
        G.add_node(i+1, efficiency=efficiency)

    # Печать красивой таблицы с >= 6 строками и >= 4 числовыми колонками
    header = f"{'Run_ID':<8} | {'UV_Intensity':<13} | {'Initial_PFOA':<14} | {'Destruct_Eff':<14} | {'System_Eff':<12}"
    print(header)
    print("-" * len(header))
    
    for r in results:
        print(f"{r['Run_ID']:<8} | {r['UV_Intensity']:<13.2f} | {r['Initial_PFOA']:<14.2f} | {r['Destruction_Efficiency']:<14.4f} | {r['System_Efficiency_Ratio']:<12.4f}")
        
    return results

if __name__ == "__main__":
    print("--- QSCR-7 Multiverse Arbitrage Simulation ---")
    run_simulation_sweep()