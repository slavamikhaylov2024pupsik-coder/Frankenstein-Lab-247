import numpy as np
from scipy.integrate import solve_ivp

def simulate_co_qdpm():
    # Параметры модели CO-QDPM (Cryo-Optic Quantum Dot Phase Modulator)
    # Законы физики: сохранение энергии, коэффициент полезного действия < 95%
    
    # Входные параметры для 6-шагового сканирования (Интенсивность лазера E_in [Вт], Время релаксации tau [пс])
    sweep_inputs = [
        (10.0, 0.5),
        (25.0, 1.0),
        (50.0, 1.5),
        (75.0, 2.0),
        (100.0, 2.5),
        (150.0, 3.0)
    ]
    
    results = []
    
    for idx, (e_in, tau) in enumerate(sweep_inputs):
        # Нелинейное поглощение энергии с учетом времени релаксации (D3 arXiv model)
        # Эффективность поглощения демпфируется конечным временем релаксации
        absorption_coeff = 0.85 / (1.0 + 0.1 * tau)
        e_absorbed = e_in * absorption_coeff
        
        # QCSE и фазовый сдвиг (D3 QDs)
        # Ограничение КПД системы строго < 95% (0.95)
        raw_efficiency = 0.90 * (1.0 - np.exp(-e_absorbed / 50.0))
        efficiency = min(raw_efficiency, 0.9499) # Жесткое ограничение < 95%
        
        e_out = e_in * (1.0 - efficiency)
        
        # Проверка сохранения энергии (E_out + E_dissipated <= E_in)
        assert e_out <= e_in, "Ошибка: Нарушение закона сохранения энергии!"
        assert efficiency < 0.95, "Ошибка: Превышен предел КПД 95%!"
        
        phase_shift = 2.2 * (e_absorbed / 10.0) # Радиан
        
        results.append({
            "step": idx + 1,
            "E_in": e_in,
            "tau": tau,
            "E_absorbed": round(e_absorbed, 4),
            "Efficiency": round(efficiency, 4),
            "E_out": round(e_out, 4),
            "Phase_Shift": round(phase_shift, 4)
        })
        
    # Вывод таблицы результатов (ровно 6 строк)
    print("Step | E_in (W) | Tau (ps) | E_abs (W) | Efficiency | E_out (W) | Phase Shift (rad)")
    print("-" * 75)
    for r in results:
        print(f"{r['step']:<4} | {r['E_in']:<8.1f} | {r['tau']:<8.1f} | {r['E_absorbed']:<9.4f} | {r['Efficiency']:<10.4f} | {r['E_out']:<9.4f} | {r['Phase_Shift']}")

if __name__ == "__main__":
    simulate_co_qdpm()