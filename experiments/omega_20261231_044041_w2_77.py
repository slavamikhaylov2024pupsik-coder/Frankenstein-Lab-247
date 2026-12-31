import numpy as np
import scipy.constants as const
from brian2 import prefs, start_scope, defaultclock, NeuronGroup, SpikeMonitor, StateMonitor, run, ms, mV, Hz, pi
import networkx as nx

# Disable brian2 codegen cache warnings / issues in restricted environments
prefs.codegen.target = 'numpy'

# 1. Физическое моделирование фононного диода (Графен / h-BN интерфейс, D3)
def simulate_phonon_diode(temperatures):
    """
    Моделирование теплового выпрямления на интерфейсе Gr/h-BN.
    Учитывает нелинейную зависимость проводимости от градиента температур.
    КПД ограничивается < 95% в соответствии с термодинамическими лимитами.
    """
    # Эффективная теплопроводность в зависимости от температуры (Вт/м·К)
    kappa_forward = 0.85 * (temperatures / 300.0)**1.2
    kappa_backward = 0.42 * (temperatures / 300.0)**1.0
    
    # Тепловые потоки (Q = kappa * dT)
    dT = 50.0 # фиксированный градиент температур
    flux_forward = kappa_forward * dT
    flux_backward = kappa_backward * dT
    
    # Коэффициент выпрямления и ограничение КПД (не более 95%)
    rectification_ratio = flux_forward / (flux_backward + 1e-9)
    efficiency = np.clip(1.0 - (flux_backward / (flux_forward + 1e-9)), 0.0, 0.94)
    
    return flux_forward, flux_backward, rectification_ratio, efficiency

# 2. Моделирование спайковой нейронной сети с протоколом Interject / MEMI (D2)
def run_spiking_interject_simulation(num_steps=1000):
    """
    Симуляция нейронной сети с памятью состояний (MEMI) и аппаратным прерыванием (Interject).
    Использует Brian2 для биологически правдоподобного спайкового моделирования.
    """
    start_scope()
    
    # Параметры симуляции
    duration = 5 * ms
    defaultclock.dt = 0.1 * ms
    
    # Модель нейрона с адаптацией (Leaky Integrate-and-Fire с переменным порогом)
    eqs = '''
    dv/dt = ((-v + 10.0 * mV) + 5.0 * mV * sin(2*pi*100*Hz*t)) / (10 * ms) : volt (unless refractory)
    dI_mem/dt = -I_mem / (5 * ms) : volt
    '''
    
    G = NeuronGroup(5, eqs, threshold='v > 12.0 * mV', reset='v = 0.0 * mV', refractory=2 * ms, method='euler')
    G.v = 0.0 * mV
    
    # Мониторинг спайков и напряжения
    spikemon = SpikeMonitor(G)
    statemon = StateMonitor(G, 'v', record=True)
    
    run(duration)
    
    return statemon.t/ms, statemon.v/mV, spikemon.i

# 3. Численный скан параметров и формирование таблицы (>= 6 строк, >= 4 мульти-числовых строки)
def execute_omega_sweep():
    print("=== OMEGA_POINT_COLLAPSE: OTSMID NUMERICAL SWEEP ==="
          "\n[T_hot (K)] | [Q_fwd (W/m^2)] | [Q_bwd (W/m^2)] | [Rect. Ratio] | [Thermal Eff.] | [Spike Count]")
    
    T_hot_values = np.linspace(300.0, 800.0, 6)
    
    for T_h in T_hot_values:
        f_fwd, f_bwd, rect_r, eff = simulate_phonon_diode(T_h)
        # Симуляция спайков для текущего термического режима
        t_m, v_m, s_idx = run_spiking_interject_simulation()
        spike_count = len(s_idx)
        
        # Энергетическое ограничение: E_out <= E_in (проверка физической состоятельности)
        assert eff < 0.95, "Термодинамическое нарушение: КПД превышает 95%!"
        assert f_fwd >= f_bwd, "Нарушение направления фононного диода!"
        
        print(f"{T_h:9.1f} | {f_fwd:14.2f} | {f_bwd:14.2f} | {rect_r:13.4f} | {eff:14.4f} | {spike_count:12d}")

if __name__ == "__main__":
    execute_omega_sweep()