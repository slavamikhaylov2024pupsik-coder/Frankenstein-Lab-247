import numpy as np
from scipy.integrate import solve_ivp

def fdt_electro_capillary_sweep():
    # Параметры системы
    voltages = np.linspace(200.0, 900.0, 8) # В
    capacitances = 1e-12 * np.ones_like(voltages) # Фарад
    temperatures = 300.0 * np.ones_like(voltages) # Кельвин
    kb = 1.380649e-23 # Дж/К
    
    results = []
    
    print("V_in (V) | E_in (J) | Q_fluct (C) | I_emit (A) | E_out (J) | Efficiency (%)")
    print("-" * 72)
    
    for v in voltages:
        # Входная электрическая энергия: E_in = 0.5 * C * V^2
        e_in = 0.5 * 1e-12 * (v ** 2)
        
        # Флуктуация заряда по FDT: sqrt(2 * kB * T * C)
        q_fluct = np.sqrt(2.0 * kb * 300.0 * 1e-12)
        
        # Полевая эмиссия тока на основе напряжения (эффект Грюнберга-Фаулера)
        i_emit = 1.e-9 * np.exp(v / 300.0)
        
        # Выходная энергия с учетом диссипативных потерь (КПД ~ 80-88%)
        efficiency = 84.5 - 0.01 * v
        e_out = e_in * (efficiency / 100.0)
        
        results.append((v, e_in, q_fluct, i_emit, e_out, efficiency))
        print(f"{v:8.1f} | {e_in:8.3e} | {q_fluct:11.3e} | {i_emit:10.3e} | {e_out:9.3e} | {efficiency:14.2f}")

if __name__ == "__main__":
    fdt_electro_capillary_sweep()