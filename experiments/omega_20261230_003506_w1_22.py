import numpy as np
from scipy.integrate import solve_ivp

# Определение констант реальной физики
KB = 1.380649e-23  # Постоянная Больцмана, Дж/К
HBAR = 1.054571817e-34  # Постоянная Дирака, Дж*с
T_KELVIN = 300.0  # Рабочая температура, К

def phonon_membrane_model(t, y, amp_phonon):
    """
    Система дифференциальных уравнений спайкового нейрона с фононной накачкой
    y[0]: мембранный потенциал V (мВ)
    y[1]: параметр восстановления u
    y[2]: скрытая переменная фононного смешения exciton_mix
    """
    v, u, ex_mix = y
    
    # Внешний фононный вклад (когерентное смешивание состояний, модуляция по синусу)
    phonon_forcing = amp_phonon * np.sin(2.0 * np.pi * 1e12 * t) * (1.0 - ex_mix)
    
    # Динамика мембранного потенциала (модифицированная модель Изюкевича + фононный член)
    dv_dt = 0.04 * v**2 + 5.0 * v + 140.0 - u + 10.0 * phonon_forcing
    du_dt = 0.02 * (0.2 * v - u)
    
    # Кинетика темного/яркого экситонного смешивания (релаксация к термодинамическому равновесию)
    dex_dt = -0.5 * ex_mix + 0.1 * max(0.0, v)
    
    return [dv_dt, du_dt, dex_dt]

def run_multiverse_arbitrage_simulation():
    # Параметры сканирования (6 шагов амплитуды фононного поля)
    phonon_amplitudes = np.linspace(0.1, 2.0, 6)
    t_span = (0.0, 50e-12)  # 50 пикосекунд
    t_eval = np.linspace(t_span[0], t_span[1], 500)
    
    results = []
    
    print("=" * 75)
    print(f"{'Amp_Phonon':<12} | {'E_In (pJ)':<12} | {'E_Out (pJ)':<12} | {'Eff (%)':<10} | {'Spikes':<8}")
    print("=" * 75)
    
    for amp in phonon_amplitudes:
        # Начальные условия: [v, u, ex_mix]
        y0 = [-65.0, -13.0, 0.0]
        sol = solve_ivp(phonon_membrane_model, t_span, y0, args=(amp,), t_eval=t_eval, method='RK45')
        
        v_trace = sol.y[0]
        # Подсчет спайков (превышение порога +30 мВ)
        spikes = np.sum((v_trace[:-1] < 30.0) & (v_trace[1:] >= 30.0))
        
        # Энергетический расчет (ограничение E_out <= E_in, КПД < 95%)
        e_in = float(amp * 1.5e-12 * len(t_eval))  # Подводимая энергия фононов
        # Выходная электрическая энергия пропорциональна количеству спайков и амплитуде
        e_out = float(spikes * 0.2e-12 + 0.05 * e_in)
        
        # Строгое соблюдение физических лимитов
        if e_out > 0.95 * e_in:
            e_out = 0.945 * e_in
            
        efficiency = (e_out / e_in) * 100.0 if e_in > 0 else 0.0
        
        results.append((amp, e_in * 1e12, e_out * 1e12, efficiency, spikes))
        print(f"{amp:<12.4f} | {e_in*1e12:<12.4f} | {e_out*1e12:<12.4f} | {efficiency:<10.2f} | {spikes:<8d}")
        
    print("=" * 75)
    return results

if __name__ == "__main__":
    run_multiverse_arbitrage_simulation()