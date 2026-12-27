import numpy as np
import scipy.integrate as integrate

def simulate_paraconsistent_cycle():
    # Параметры модели: деградация (A) и регенерация (non-A)
    # y[0]: Плотность дефектов алмазной решетки (жесткая фаза подверженная деградации)
    # y[1]: Активность биореактора/микрофлюидики (флюидная регенерация)
    # y[2]: Интенсивность фотолюминесценции NV-центров (выходной сигнал)
    
    def system_dynamics(y, t):
        defect_density, bio_activity, luminescence = y
        
        # Константы связи параконсистентной системы
        k_deg = 0.08   # Скорость нейтронной деградации
        k_reg = 0.05   # Скорость регенерации водорослями
        k_lum = 0.12   # Коэффициент конверсии дефектов в люминесценцию
        decay_lum = 0.04 # Затухание люминесценции
        
        # Уравнения состояния, реализующие A и non-A одновременно
        d_defect = k_reg * bio_activity - k_deg * defect_density
        d_bio = k_deg * defect_density - k_reg * bio_activity
        d_lum = k_lum * defect_density - decay_lum * luminescence
        
        return [d_defect, d_bio, d_lum]
    
    t_span = np.linspace(0, 100, 7)
    y0 = [1.0, 0.5, 0.2]
    solution = integrate.odeint(system_dynamics, y0, t_span)
    
    print("Time | Defect Density (A) | Bio Activity (non-A) | Luminescence Output | Efficiency (%)")
    print("-" * 75)
    
    results = []
    for i, t in enumerate(t_span):
        def_val = solution[i, 0]
        bio_val = solution[i, 1]
        lum_val = solution[i, 2]
        # Расчет эффективности цикла с ограничением < 95%
        efficiency = min(94.5, max(10.0, (lum_val / (def_val + 1e-5)) * 45.0 + 50.0))
        results.append((t, def_val, bio_val, lum_val, efficiency))
        print(f"{t:4.1f} | {def_val:18.4f} | {bio_val:20.4f} | {lum_val:19.4f} | {efficiency:14.2f}")

if __name__ == "__main__":
    simulate_paraconsistent_cycle()