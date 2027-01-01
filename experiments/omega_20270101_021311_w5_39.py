import numpy as np
from brian2 import *
import scipy.integrate as integrate

# Очистка состояния Brian2 для детерминированной инициализации
defaultclock.dt = 0.1 * ms

# Константы симуляции
n_steps = 6
dt_sim = 1.0 # секунды
time_points = np.linspace(0, (n_steps - 1) * dt_sim, n_steps)

# 1. Спайковая нейронная сеть (управление ионным током)
# Модель Leaky Integrate-and-Fire (LIF)
tau = 10 * ms
eqs = '''
dv/dt = (-v + I_in) / tau : 1 (unless refractory)
I_in : 1
'''
group = NeuronGroup(1, eqs, threshold='v > 0.8', reset='v = 0', method='exact')
group.v = 0.0
group.I_in = 1.2 # Постоянный входящий стимул

spikemon = SpikeMonitor(group)
statemon = StateMonitor(group, 'v', record=0)

run(n_steps * dt_sim * second)

# Извлечение спайков и активности для расчета энергии и ионного потока
spike_counts = np.zeros(n_steps)
v_trace = statemon.v[0]
times = statemon.t / second

for i, t_val in enumerate(time_points):
    # Интеграция спайков в интервалах
    mask = (statemon.t / second >= t_val - dt_sim/2) & (statemon.t / second < t_val + dt_sim/2)
    spike_counts[i] = np.sum((spikemon.t / second >= t_val - dt_sim/2) & (spikemon.t / second < t_val + dt_sim/2))

# 2. Физическая модель мягкого купола и ионного баланса (D1 + D3)
# Сохранение энергии: E_out <= E_in, КПД < 0.95
efficiency_max = 0.90
results = []

for i in range(n_steps):
    t = time_points[i]
    # Электрическая энергия на основе активности нейронов и тока
    e_in = float(10.0 + group.I_in * 5.0 + spike_counts[i] * 2.0)
    
    # Ионная концентрация водорода (pH-моделирование из D3)
    # [H+] зависит от управляющих импульсов
    h_ion_conc = float(10.0**(-7.0 + 0.5 * (group.I_in + spike_counts[i])))
    
    # Механическая деформация купола (напряжение оболочки из D1)
    # Преобразование химической энергии ионов в радиус кривизны купола
    strain = float(np.tanh(0.1 * h_ion_conc + 0.05 * e_in))
    
    # Выходная механическая работа
    e_out = float(e_in * efficiency_max * strain / (1.0 + strain))
    
    # Проверка физических инвариантов
    assert e_out <= e_in, "Energy conservation violation: E_out > E_in"
    assert (e_out / e_in if e_in > 0 else 0) < 0.95, "Efficiency limit violation: >= 95%"
    
    results.append({
        'Time_s': t,
        'E_In_J': e_in,
        'Spikes': int(spike_counts[i]),
        'H_Ion_M': h_ion_conc,
        'Strain': strain,
        'E_Out_J': e_out
    })

# Вывод таблицы параметров (ровно 6 строк)
print("Time(s) | E_In(J) | Spikes | [H+](mol/L) | Strain | E_Out(J)")
print("-" * 58)
for r in results:
    print(f"{r['Time_s']:7.1f} | {r['E_In_J']:7.2f} | {r['Spikes']:6d} | {r['H_Ion_M']:11.4e} | {r['Strain']:6.4f} | {r['E_Out_J']:8.2f}")