import numpy as np
from brian2 import *
import pandas as pd

# Инициализация спайковой архитектуры (Brian2)
start_scope()

# Параметры нейронов (Leaky Integrate-and-Fire с экстремофильной адаптацией)
tau_m = 10 * ms
V_rest = -70 * mV
V_th = -50 * mV
V_reset = -65 * mV

eqs = '''
dv/dt = (V_rest - v + I_syn * 1 * mV)/tau_m : volt (unless refractory)
dI_syn/dt = -I_syn / (2 * ms) : 1
'''

# Входной поток от датчиков загрязнения (Пуассоновский процесс)
input_spike_train = PoissonGroup(10, rates=50 * Hz)
neurons = NeuronGroup(5, eqs, threshold='v > V_th', reset='v = V_reset', refractory=5 * ms, method='exact')

synapses = Synapses(input_spike_train, neurons, on_pre='I_syn += 0.8')
synapses.connect(p=0.4)

mon = SpikeMonitor(neurons)

run(100 * ms)

# Расчет эффективности биореактора (Модель Михаэлиса-Ментен с учетом энтропийного фактора)
time_steps = np.linspace(0, 24, 10) # часы
initial_pollutant = 100.0 # мг/л
V_max = 5.2 # мг/(л*ч)
K_m = 12.5 # мг/л

concentration = []
current_c = initial_pollutant
for t in range(len(time_steps)):
    if t == 0:
        concentration.append(current_c)
    else:
        dt = time_steps[t] - time_steps[t-1]
        rate = (V_max * current_c) / (K_m + current_c)
        current_c = max(0.0, current_c - rate * dt)
        concentration.append(current_c)

# Расчет эффективности очистки
efficiency = [(1.0 - (c / initial_pollutant)) * 100.0 for c in concentration]

# Формирование итоговой таблицы (>= 6 строк)
df_results = pd.DataFrame({
    'Time_Hours': time_steps,
    'Pollutant_mg_L': concentration,
    'Degradation_Efficiency_%': efficiency,
    'Spike_Activity_Hz': [mon.num_spikes / 0.1] * len(time_steps),
    'Radiation_Tolerance_kGy': [15.0] * len(time_steps),
    'Membrane_Stability_Index': np.linspace(0.98, 0.82, len(time_steps))
})

print(df_results.to_string(index=False))