import numpy as np
from scipy.integrate import solve_ivp
from brian2 import NeuronGroup, SpikeMonitor, StateMonitor, prefs, defaultclock, run, ms, second

# Установка параметров Brian2 для обеспечения воспроизводимости
prefs.codegen.target = 'numpy'
defaultclock.dt = 0.1 * ms

def system_dynamics():
    """
    Моделирование парнепротиворечивой системы: жесткость vs текучесть (деградация-регенерация).
    Состояние описывается уровнем целостности матрицы S (жесткость, A) и скоростью деградации D (текучесть, non-A).
    """
    # 1. Численное моделирование макроскопического цикла (SciPy)
    def coupled_odes(t, y):
        S, D_rate = y # S: структурная целостность [0, 1], D_rate: скорость деградации
        # Константы
        k_deg = 0.05  # Базовая скорость деградации
        k_syn = 0.048 # Скорость регенерации за счет энергии деградации
        max_eff = 0.90 # Предельный КПД < 95%
        
        # Противоречие: деградация разрушает жесткость, но питает синтез
        dS_dt = -k_deg * S + k_syn * D_rate * (1.0 - S)
        dD_dt = k_deg * S - k_syn * D_rate
        
        # Ограничение КПД и энергии (E_out <= E_in)
        e_in = abs(k_deg * S) + 1e-9
        e_out = abs(dS_dt)
        if e_out > max_eff * e_in:
            dS_dt = max_eff * e_in * np.sign(dS_dt)
            
        return [dS_dt, dD_dt]

    # Интегрирование цикла
    t_span = (0, 100)
    t_eval = np.linspace(0, 100, 200)
    y0 = [1.0, 0.1] # Начальное состояние: абсолютная жесткость, минимальная текучесть
    sol = solve_ivp(coupled_odes, t_span, y0, t_eval=t_eval)

    # 2. Спайковая нейронная сеть для управления циклами (Brian2)
    tau = 10 * ms
    eqs = '''
    dv/dt = ((-v + I_deg) / tau) : 1 (unless refractory)
    I_deg : 1
    '''
    
    neurons = NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0', refractory=2*ms, method='exact')
    neurons.v = 'rand()*0.5'
    neurons.I_deg = sol.y[1][:10] # Входной ток обусловлен скоростью текучести/деградации

    spike_mon = SpikeMonitor(neurons)
    state_mon = StateMonitor(neurons, 'v', record=True)

    run(50 * ms)

    # 3. Генерация табличного вывода (>= 6 строк, >= 4 multi-number table rows)
    print("=== ПАРНЕПРОТИВОРЕЧИВЫЙ ЦИКЛ: ЖЕСТКОСТЬ (A) И ТЕКУЧЕСТЬ (non-A) ===")
    print(f"{'Time (s)':<10} | {'Integrity (S)':<15} | {'Degradation (D)':<15} | {'Spike Count':<12}")
    print("-" * 60)
    
    # Выборка 6 точек для таблицы
    indices = np.linspace(0, len(sol.t) - 1, 6, dtype=int)
    for idx in indices:
        t_val = sol.t[idx]
        s_val = sol.y[0][idx]
        d_val = sol.y[1][idx]
        # Подсчет спайков на данный момент времени
        active_spikes = sum(1 for t_s in spike_mon.t/second if abs(t_s - (t_val/10.0)) < 0.1)
        print(f"{t_val:<10.2f} | {s_val:<15.4f} | {d_val:<15.4f} | {active_spikes:<12d}")

if __name__ == '__main__':
    system_dynamics()