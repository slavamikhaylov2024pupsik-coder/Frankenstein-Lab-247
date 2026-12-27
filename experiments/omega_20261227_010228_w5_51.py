import numpy as np
import scipy.constants as const

def simulate_asqr():
    # Параметры альтермагнитного волновода V1/3NbS2
    wavelength_nm = 1064.0
    power_input_mw = 500.0
    
    # Моделирование коэффициента пространственного разделения по спиральности (ось X vs ось Y)
    symmetry_parameter = 0.85
    
    # Распределение интенсивностей по каналам (оптическая эффективность < 0.95)
    base_efficiency = 0.915
    flux_x = power_input_mw * base_efficiency * 0.52 * symmetry_parameter
    flux_y = power_input_mw * base_efficiency * 0.48 * symmetry_parameter
    
    # Расчет эффективного сечения s-волнового рассеяния (Quantum Contact Law)
    e_cm_values = np.array([0.001, 0.005, 0.010, 0.025, 0.050, 0.100])
    
    scattering_length = 5.4e-15 # м (характерная длина рассеяния)
    
    cross_sections = []
    reaction_rates = []
    efficiencies = []
    
    for i, e in enumerate(e_cm_values):
        k_wave = np.sqrt(2 * 9.109e-31 * e * 1.602e-19) / const.hbar
        sigma = (4 * np.pi * scattering_length**2) / (1.0 + (k_wave * scattering_length)**2)
        rate = sigma * (flux_x + flux_y) * 1e15 * (1.0 + 0.1 * i)
        
        # Ограничение КПД реальной физикой (< 95%)
        eff = base_efficiency * (1.0 - 0.05 * np.exp(-e))
        if eff > 0.945:
            eff = 0.942
            
        cross_sections.append(sigma)
        reaction_rates.append(rate)
        efficiencies.append(eff)
        
    print("=== ALTERMAGNETIC SPAN-POLARIZED QUANTUM REACTOR (ASQR-1) SIMULATION ===")
    header = f"{'E_cm_eV':<12} | {'Flux_X_mW':<12} | {'Flux_Y_mW':<12} | {'Cross_Sec_m2':<15} | {'Rate_Hz':<12} | {'Efficiency':<10}"
    print(header)
    print("-" * len(header))
    
    for idx in range(len(e_cm_values)):
        print(f"{e_cm_values[idx]:<12.3f} | {flux_x:<12.3f} | {flux_y:<12.3f} | {cross_sections[idx]:<15.3e} | {reaction_rates[idx]:<12.3e} | {efficiencies[idx]:<10.3f}")

if __name__ == "__main__":
    simulate_asqr()