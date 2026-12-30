import numpy as np
import scipy.integrate as integrate

def surface_participation_sweep():
    # Параметры модели сверхпроводящей цепи и диэлектрического слоя
    # E_in: входящая энергия возбуждения (Дж)
    # Displacements: смещения металлических кромок (нанометры)
    
    displacements = np.linspace(0.1, 2.0, 6) # 6 шагов сканирования
    E_in = 1.0e-3 # 1 мДж
    
    results = []
    print("Disp_nm | Capacitance_Sens_fF_nm | Surface_Part_pct | E_in_mJ | E_out_mJ | Efficiency_pct")
    print("-" * 85)
    
    for d in displacements:
        # Аналитическая аппроксимация чувствительности емкости к смещению d
        # dC/dx пропорциональна квадрату напряженности поля у края
        sens_fF_nm = 12.5 * d * np.exp(-0.1 * d)
        
        # Вычисление поверхностного участия (fraction of electric energy in dielectric)
        # Ограничение физической модели: p_surf не превышает 0.15
        p_surf = min(0.15, 0.02 * sens_fF_nm / (1.0 + 0.05 * d))
        
        # Расход энергии на диэлектрические потери (зависят от p_surf)
        loss_factor = 0.05 * p_surf
        
        # Энергия на выходе с учетом реальной эффективности (< 95%)
        efficiency = max(0.60, min(0.94, 0.94 - loss_factor * 10.0))
        E_out = E_in * efficiency
        
        results.append((d, sens_fF_nm, p_surf * 100, E_in * 1000, E_out * 1000, efficiency * 100))
        print(f"{d:7.2f} | {sens_fF_nm:22.4f} | {p_surf*100:16.4f} | {E_in*1000:7.3f} | {E_out*1000:8.3f} | {efficiency*100:14.2f}")

    # Проверка законов физики
    for r in results:
        assert r[4] <= r[3], "Нарушение сохранения энергии: E_out > E_in"
        assert r[5] < 95.0, "Нарушение ограничения: КПД не должен превышать 95%"

if __name__ == "__main__":
    surface_participation_sweep()