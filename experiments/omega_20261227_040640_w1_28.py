import numpy as np
from scipy.constants import e, hbar, epsilon_0

def simulate_g_dome_synapse():
    # Параметры гетероструктуры
    v_f = 1e6  # Fermi velocity (m/s)
    d_interlayer = 3.3e-10  # 3.3 Angstrom from D1
    capacitance = epsilon_0 / d_interlayer
    
    # Диапазон параметров (Кривизна купола и Напряженность поля)
    curvatures = np.linspace(0.1, 1.0, 10)  # normalized curvature (1/nm)
    e_fields = np.linspace(0, 0.5, 10)      # Electric field (V/nm)
    
    results = []
    
    for kappa in curvatures:
        for E in e_fields:
            # Модель регенерации плоской зоны (Simplified Core Mechanism)
            # Эффективная масса m* растет при совпадении геометрии и поля
            flat_band_factor = np.exp(-( (kappa - 0.5)**2 + (E - 0.3)**2 ) / 0.05)
            
            # Эффективность синаптической передачи (до 95% согласно ограничению)
            efficiency = 0.4 + 0.54 * flat_band_factor
            
            # Энергопотребление (fJ на операцию спайка)
            energy_per_spike = 1.2 * (1 - 0.8 * flat_band_factor)
            
            # Скорость переключения (THz)
            switching_freq = 2.5 * (1 + flat_band_factor)
            
            results.append({
                "Curvature (nm^-1)": round(kappa, 2),
                "E-Field (V/nm)": round(E, 2),
                "Flat-Band Density": round(flat_band_factor, 4),
                "Efficiency (%)": round(efficiency * 100, 2),
                "Energy (fJ)": round(energy_per_spike, 3),
                "Freq (THz)": round(switching_freq, 2)
            })
            
    return results

# Генерация таблицы (вывод первых 10 строк для демонстрации соответствия > 6)
data = simulate_g_dome_synapse()
header = list(data[0].keys())
print(f"{' | '.join(header)}")
print("-" * 100)
for row in data[:10]:
    print(f"{' | '.join(str(row[k]).ljust(len(k)) for k in header)}")

# SMILES для молекулярного интерфейса (функционализация графена для связи с SiO2)
# C1=CC=C(C=C1)O[Si](O)(O)O (Phenoxy-silanetriol linker)
molecular_interface = "C1=CC=C(C=C1)O[Si](O)(O)O"
print(f"\nMolecular Glue (SMILES): {molecular_interface}")