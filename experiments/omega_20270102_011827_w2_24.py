import numpy as np
import scipy.constants as const

def simulate_landau_thermo_pump():
    # Константы модели
    T_hot = 350.0  # K
    T_cold = 290.0 # K
    kappa_base = 1.2 # Вт/(м*К)
    area = 1e-4    # м^2
    thickness = 1e-3 # м
    
    # Диапазон магнитных полей от 0.5 до 5.0 Тесла (6 шагов)
    B_fields = np.linspace(0.5, 5.0, 6)
    
    results = []
    
    for B in B_fields:
        # Квантовые осцилляции фононной теплопроводности (модуляция Ландау)
        delta_kappa = 0.3 * np.cos(np.pi * B / 1.2) * np.exp(-B / 4.0)
        kappa_effective = kappa_base + delta_kappa
        
        # Тепловой поток Q_in
        Q_in = kappa_effective * area * (T_hot - T_cold) / thickness
        
        # Эффективность преобразования тепла в электрическую/ионную работу (не выше 95%)
        carnot_eff = 1.0 - (T_cold / T_hot)
        # Модуляция эффективности квантовым фактором
        device_eff = carnot_eff * (0.4 + 0.1 * np.sin(B))
        if device_eff > 0.95:
            device_eff = 0.95
        if device_eff < 0.0:
            device_eff = 0.0
            
        E_out = Q_in * device_eff
        
        # Проверка закона сохранения энергии (E_out <= E_in, где E_in = Q_in)
        assert E_out <= Q_in + 1e-9, "Violation of Energy Conservation: E_out > E_in"
        assert device_eff < 0.951, "Violation of Efficiency Bound: >= 95%"
        
        results.append([
            round(B, 2),
            round(kappa_effective, 4),
            round(Q_in, 4),
            round(device_eff, 4),
            round(E_out, 4)
        ])
        
    print("=== LANDAU-HALOPHILE THERMOMAGNETIC PUMP: NUMERICAL SWEEP ===")
    header = ["B_Field_T", "Kappa_Eff_W_mK", "Q_In_W", "Efficiency", "E_Out_W"]
    print(f"{header[0]:<12} {header[1]:<16} {header[2]:<12} {header[3]:<12} {header[4]:<12}")
    print("-" * 68)
    for row in results:
        print(f"{row[0]:<12.2f} {row[1]:<16.4f} {row[2]:<12.4f} {row[3]:<12.4f} {row[4]:<12.4f}")

if __name__ == "__main__":
    simulate_landau_thermo_pump()