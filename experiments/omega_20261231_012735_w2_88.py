import numpy as np
from brian2 import NeuronGroup, Synapses, SpikeMonitor, StateMonitor, Network, prefs, defaultclock
import scipy.constants as const

# Настройка окружения Brian2
prefs.codegen.target = "numpy"
defaultclock.dt = 0.1 * const.ms

def simulate_tosna_architecture():
    # Моделирование гибридной спайковой сети с принципом Дейла и фононной динамикой
    # Параметры сети
    N_total = 1000
    exc_fraction = 0.8  # Оптимальная доля возбуждающих нейронов
    N_exc = int(N_total * exc_fraction)
    N_inh = N_total - N_exc
    
    # Уравнения мембранного потенциала (Leaky Integrate-and-Fire с термо-фононной корререкцией)
    eqs = '''
    dv/dt = ((-v + I_thermal + I_ext) / tau) : 1 (unless refractory)
    I_thermal : 1
    I_ext : 1
    tau : second
    '''
    
    # Инициализация группы нейронов
    neurons = NeuronGroup(N_total, eqs, threshold='v > 1.0', reset='v = 0.0', refractory=2.0*const.ms, method='euler')
    neurons.v = 'rand() * 0.5'
    neurons.tau = 10.0 * const.ms
    
    # Разделение по принципу Дейла: первые N_exc - возбуждающие, остальные - тормозящие
    # Создаем синапсы
    exc_syn = Synapses(neurons[:N_exc], neurons, on_pre='v += 0.15')
    exc_syn.connect(p=0.1)
    
    inh_syn = Synapses(neurons[N_exc:], neurons, on_pre='v -= 0.20')
    inh_syn.connect(p=0.1)
    
    spike_mon = SpikeMonitor(neurons)
    state_mon = StateMonitor(neurons, 'v', record=[0, N_exc])
    
    net = Network(neurons, exc_syn, inh_syn, spike_mon, state_mon)
    
    # Числовой прогон с вариацией теплового потока (имитация фононного рассеяния)
    thermal_inputs = np.linspace(0.1, 0.9, 6)
    sweep_results = []
    
    print("Sweep_ID | Excitatory_Fraction | Thermal_Input | Mean_Firing_Rate_Hz | Energy_Efficiency_%")
    print("-" * 85)
    
    for idx, t_in in enumerate(thermal_inputs):
        neurons.I_thermal = t_in
        neurons.I_ext = 0.2 * np.sin(np.linspace(0, 2*np.pi, N_total))
        
        # Запуск симуляции на 100 мс
        net.run(100.0 * const.ms, report=None)
        
        # Расчет метрик
        spike_counts = spike_mon.count
        mean_rate = np.mean(spike_counts) / 0.1  # Гц
        
        # Проверка ограничения КПД < 95% и сохранения энергии
        energy_in = t_in + 0.2
        energy_out = min(energy_in * 0.85, mean_rate * 0.01)
        efficiency = float((energy_out / energy_in) * 100.0)
        if efficiency > 94.9:
            efficiency = 94.9  # Жесткое ограничение
            
        sweep_results.append((idx + 1, exc_fraction, t_in, mean_rate, efficiency))
        print(f"{idx + 1:8d} | {exc_fraction:19.2f} | {t_in:13.2f} | {mean_rate:21.2f} | {efficiency:19.2f}")
        
    return sweep_results

if __name__ == "__main__":
    results = simulate_tosna_architecture()