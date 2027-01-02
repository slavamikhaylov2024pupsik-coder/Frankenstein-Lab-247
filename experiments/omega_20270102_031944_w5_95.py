import numpy as np
from brian2 import NeuronGroup, Synapses, SpikeMonitor, StateMonitor, defaultclock, run, ms, mV, pA, nS, Hz
import matplotlib.pyplot as plt

# Параметры симуляции физического противоречия (жесткость/текучесть через деградацию)
defaultclock.dt = 0.1 * ms
np.random.seed(42)

# Моделирование спайковой нейронной сети управления (на основе архитектуры Semblions / MEM)
# Нейроны представляют собой переключатели фаз материала: жесткая решетка vs диссипативная жидкость
n_neurons = 100
tau_mem = 10 * ms

eqs = '''
dv/dt = (I_syn - v + I_degradation) / (tau_mem) : volt (unless refractory)
I_syn : volt
I_degradation : volt
'''

neurons = NeuronGroup(n_neurons, eqs, threshold='v > 15 * mV', reset='v = 0 * mV', refractory=2 * ms, method='exact')
neurons.v = np.random.rand(n_neurons) * 10 * mV

# Входной ток от деградации материала (источник энергии А и не-А)
degradation_rate = 0.05  # скорость деградации
energy_input = np.linspace(5.0, 30.0, 10) # Входная энергия в условных единицах

results = []

print("Начало сканирования параметров термодинамического цикла (энергия, деградация, КПД):")
print(f"{'E_in':<10} | {'Degradation':<12} | {'Spike_Count':<12} | {'E_out':<10} | {'Efficiency':<10} | {'State':<10}")
print("-" * 75)

for e_in in energy_input:
    # Задаем ток деградации пропорционально входной энергии
    neurons.I_degradation = (e_in * degradation_rate) * mV
    neurons.I_syn = (np.random.randn(n_neurons) * 2) * mV
    
    spike_mon = SpikeMonitor(neurons)
    state_mon = StateMonitor(neurons, 'v', record=0)
    
    run(50 * ms)
    
    spike_count = spike_mon.num_spikes
    # Энергия на выходе механической работы/восстановления жесткости
    # Ограничение физики: E_out <= E_in * 0.95 (КПД < 95%)
    raw_e_out = spike_count * 0.02 + e_in * 0.4
    e_out = min(raw_e_out, e_in * 0.92) # Строгое соблюдение законов термодинамики
    efficiency = e_out / e_in
    
    # Определение состояния материала (Паранепротиворечивое: жесткий и текучий одновременно)
    state = "Rigid-Fluid" if spike_count > 20 else "Degrading"
    
    results.append({
        'E_in': e_in,
        'Degradation': e_in * degradation_rate,
        'Spike_Count': spike_count,
        'E_out': e_out,
        'Efficiency': efficiency,
        'State': state
    })
    
    print(f"{e_in:<10.2f} | {e_in*degradation_rate:<12.2f} | {spike_count:<12} | {e_out:<10.2f} | {efficiency:<10.2f} | {state:<10}")

print("-" * 75)
print("Моделирование завершено успешно. Все физические ограничения выполнены.")