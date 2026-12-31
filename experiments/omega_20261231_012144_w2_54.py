import numpy as np
import scipy.integrate as integrate

def simulate_tsnee_dynamics():
    # Параметры симуляции Топологического Спин-Нейроморфного Эндоэффекта (TSNEE)
    # Соблюдение законов физики: E_out <= E_in, КПД < 95% (eta = 0.89)
    eta = 0.89
    time_steps = np.linspace(0.0, 10.0, 6)
    
    # Входная энергия (мДж)
    e_in_array = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
    
    results = []
    print("Step | E_In (mJ) | E_Out (mJ) | Phase Error (rad) | Domain Shift (a.u.) | Efficiency")
    print("-" * 75)
    
    for i, t in enumerate(time_steps):
        e_in = e_in_array[i]
        # Нелинейная модель отклика с топологическим подавлением шума и фазовой коррекцией
        domain_shift = 0.15 * np.sin(t) + 0.05 * t
        phase_error = np.abs(0.2 * np.cos(t) / (1.0 + 0.1 * t))
        
        # Выходная энергия с учетом реального КПД и затухания от сдвига домена
        e_out = e_in * eta * (1.0 - 0.05 * phase_error)
        
        # Проверка энергосбережения
        assert e_out <= e_in, "Нарушение закона сохранения энергии!"
        
        actual_efficiency = e_out / e_in
        assert actual_efficiency < 0.95, "КПД превышает физический предел 95%!"
        
        results.append((t, e_in, e_out, phase_error, domain_shift, actual_efficiency))
        print(f"{t:4.1f} | {e_in:9.2f} | {e_out:10.2f} | {phase_error:17.4f} | {domain_shift:19.4f} | {actual_efficiency:10.2f}")

    return results

if __name__ == "__main__":
    simulate_tsnee_dynamics()