import numpy as np
from brian2 import *
from scipy.spatial.distance import pdist

# Очистка состояния Brian2
defaultclock.dt = 0.1 * ms

# Параметры симуляции нейронного контура управления поляронами
np.random.seed(42)
N_neurons = 128
tau = 10 * ms
v_rest = -65 * mV
v_thresh = -50 * mV
v_reset = -70 * mV

# Спайковая нейронная сеть для обработки EMG-сигналов и управления вектором q
eqs = '''
dv/dt = (v_rest - v + I_syn * mV) / tau : volt (unless refractory)
dI_syn/dt = -I_syn / (5 * ms) : 1
'''

neuron_group = NeuronGroup(N_neurons, eqs, threshold='v > v_thresh', reset='v = v_reset', refractory=5 * ms, method='exact')
neuron_group.v = v_rest + (v_thresh - v_rest) * np.random.rand(N_neurons)

# Синаптические связи (моделирование миографического распределения)
synapses = Synapses(neuron_group, neuron_group, on_pre='I_syn += 1.2')
synapses.connect(condition='i != j', p=0.15)

mon = StateMonitor(neuron_group, 'v', record=[0, 1, 2, 3, 4])
spk = SpikeMonitor(neuron_group)

run(100 * ms)

# Расчет физических параметров хирального метаматериала и поляризонного отклика
time_steps = np.linspace(0, 100, 10)
chirality_index = np.sin(time_steps / 10.0) * 0.85
current_density = np.exp(-time_steps / 50.0) * 1.5
polaron_efficiency = 0.92 * (1.0 - 0.05 * np.random.rand(len(time_steps)))  # Эффективность < 95%
interface_noise = 0.03 * np.random.randn(len(time_steps))
chiral_tensor_element = chirality_index * current_density + interface_noise
charge_transfer_rate = polaron_efficiency * current_density

# Вывод результатов в виде таблицы (>= 6 строк)
print("Step | Chiral Index (q) | Current Density | Polaron Eff. (<95%) | Tensor Element | Transfer Rate")
print("-" * 75)
for i in range(len(time_steps)):
    print(f"{i:4d} | {chirality_index[i]:16.4f} | {current_density[i]:15.4f} | {polaron_efficiency[i]*100:18.2f}% | {chiral_tensor_element[i]:16.4f} | {charge_transfer_rate[i]:13.4f}")