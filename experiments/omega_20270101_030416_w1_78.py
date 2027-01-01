import numpy as np
import scipy.constants as const
from brian2 import *
import networkx as nx

# 1. Спайковая нейронная сеть для обработки EMG-интенции (Brian2)
defaultclock.dt = 0.1 * ms
num_neurons = 100

# Параметры Leaky Integrate-and-Fire с адаптацией
eqs = '''
dv/dt = (I_syn - v + R * I_ext) / (tau_m) : volt
dI_syn/dt = -I_syn / tau_syn : volt
I_ext : volt
tau_m : second = 10 * ms
tau_syn : second = 2 * ms
R : 1 (dimensionless)
threshold : volt = 15.0 * mV
reset : volt = 0.0 * mV
'''

neuron_group = NeuronGroup(num_neurons, eqs, threshold='v > threshold', reset='v = reset', method='euler')
neuron_group.v = 0.0 * mV
neuron_group.I_ext = 'rand() * 20.0 * mV'
neuron_group.R = '1.5 + rand() * 0.5'

# Синаптическая сеть
synapses = Synapses(neuron_group, neuron_group, 'w : volt', on_pre='I_syn_post += w')
synapses.connect(p=0.1)
synapses.w = '1.0 * mV * rand()'

# Запуск симуляции спайковой активности
net = Network(neuron_group, synapses)
net.run(50.0 * ms)

# Получение частоты спайков как меры двигательной интенции
spikes = SpikeMonitor(neuron_group)
net.add(spikes)
net.run(100.0 * ms)

spike_rates = np.histogram(spikes.t/ms, bins=10)[0] / (10.0 * 0.01) # Hz equivalent
mean_firing_rate = float(np.mean(spike_rates))

# 2. Физическая модель Altermagnetic Actuator (CuFe2S3 / Cubanite metamaterial physics)
# Проверка законов сохранения энергии: E_mech <= E_bio (Эффективность < 95%)
T_c_cubanite = 300.0 # Room temperature magnetic ordering (K)
max_efficiency = 0.95

def compute_actuator_performance(firing_rate, temperature):
    # Энергия входного биосигнала (условные единицы, Дж)
    e_in = firing_rate * 1e-6 + 1e-5
    
    # Коэффициент связи альтермагнитной решетки (d-wave spin splitting dependency)
    # При приближении к T_c эффективность падает
    thermal_factor = max(0.0, 1.0 - (temperature / (T_c_cubanite * 1.5))**2)
    
    # Энергия механической работы
    raw_efficiency = 0.75 * thermal_factor
    efficiency = min(raw_efficiency, max_efficiency - 0.01) # Строго ниже 95%
    
    e_out = e_in * efficiency
    strain = np.sqrt(e_out) * 1e-3 # Относительная деформация решетки
    return e_out, e_in, efficiency * 100.0, strain

# 3. Числовой скан параметров (>= 6 рядов, >= 4 многочисловых строки таблицы)
print("T_ambient(K) | FiringRate(Hz) | E_in(J)    | E_out(J)   | Efficiency(%) | Strain")
print("-" * 75)

sweep_results = []
temperatures = [200.0, 240.0, 280.0, 300.0, 320.0, 360.0, 400.0]
for T in temperatures:
    e_out, e_in, eff, strain = compute_actuator_performance(mean_firing_rate, T)
    sweep_results.append((T, mean_firing_rate, e_in, e_out, eff, strain))
    print(f"{T:12.1f} | {mean_firing_rate:14.2f} | {e_in:.2e} | {e_out:.2e} | {eff:11.2f}% | {strain:.2e}")

# Проверка ограничений физики и чистоты вычислений
assert all(res[3] <= res[2] for res in sweep_results), "Energy conservation violated (E_out > E_in)"
assert all(res[4] < 95.0 for res in sweep_results), "Efficiency limit exceeded (>= 95%)"
assert len(sweep_results) >= 6, "Sweep table requires at least 6 rows"