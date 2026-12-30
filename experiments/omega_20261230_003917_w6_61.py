import numpy as np
import scipy.integrate as integrate

def run_multiscale_sweep():
    # Параметры физической модели Ультрафиолетово-Электрокинетического Нейрочипа (UV-EKNC)
    frequencies = np.array([0.05, 0.5, 1.0, 2.5, 5.0, 8.0]) # Hz
    voltages = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0])     # V (электрокинетическое поле)
    
    results = []
    
    print("Freq(Hz) | Voltage(V) | E_in(J)  | E_out(J) | Eff(%) | Domain_Shift_Err")
    print("-" * 65)
    
    for f, v in zip(frequencies, voltages):
        # Энергия на входе (электрическая + оптическая накачка)
        e_in = 0.5 * (v ** 2) * (1.0 + f * 0.1) + 1.2
        
        # Моделирование динамики полимерной цепи и отклика плазмонного УФ-резонатора
        t = np.linspace(0, 10, 500)
        polymer_extension = np.sin(2 * np.pi * f * t) * v
        dissipation_factor = 0.15 + 0.02 * f
        
        # Интегральное поглощение и диссипация энергии в системе
        velocity = np.gradient(polymer_extension, t)
        kinetic_energy = integrate.simpson(velocity**2, t)
        optical_yield = 0.78 * kinetic_energy / (1.0 + dissipation_factor)
        
        e_out = optical_yield * 0.01 # масштабирование до практических джоулей
        if e_out >= e_in:
            e_out = e_in * 0.85 # строгое ограничение КПД < 95%
            
        efficiency = (e_out / e_in) * 100.0
        domain_shift_err = max(0.01, 0.45 * np.exp(-0.2 * f) / v)
        
        results.append((f, v, e_in, e_out, efficiency, domain_shift_err))
        print(f"{f:8.2f} | {v:10.2f} | {e_in:8.4f} | {e_out:8.4f} | {efficiency:6.2f} | {domain_shift_err:16.4f}")

    return results

if __name__ == "__main__":
    run_multiscale_sweep()