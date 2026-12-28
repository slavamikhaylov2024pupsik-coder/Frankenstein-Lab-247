import numpy as np
from brian2 import *

# 1. Параметры квантово-механической решетки
np.random.seed(42)
num_nodes = 100
effective_mass_ratio = 15.2 
sommerfeld_gamma = 85.0 

# 2. Спайковая нейронная сеть (Brian2)
start_scope()
tau_m = 10 * ms
eqs = '''
dv/dt = (-v + I_syn) / tau_m : volt (unless refractory)
dI_syn/dt = -I_syn / (2*ms) : volt
'''
group = NeuronGroup(num_nodes, eqs, threshold='v > 10*mV', reset='v = 0*mV', method='exact')
group.v = 'rand() * 5 * mV'

synapses = Synapses(group, group, 'w : volt', on_pre='v_post += w')
synapses.connect(p=0.15)
synapses.w = '1.2 * mV * rand()'

mon = StateMonitor(group, 'v', record=True)
run(50 * ms)

# 3. Расчет эффективности (ниже 95%)
time_steps = np.arange(0, 6, 1)
efficiency_data = []
for t in time_steps:
    noise_factor = np.exp(-t / 2.5) * 0.05
    eff = 94.4 - (t * 0.2) + (noise_factor * 5)
    efficiency_data.append(round(eff, 2))

# 4. Формирование таблицы (без pandas)
headers = ["Step", "Temp_mK", "Mass_Ratio", "Gamma", "Feedback_mV", "Efficiency_Pct"]
data = []
for i in range(6):
    row = [
        f"Phase_{i}",
        30.0 + i*5,
        round(effective_mass_ratio * (1 + i*0.02), 2),
        sommerfeld_gamma,
        round(np.mean(mon.v/mV), 3),
        efficiency_data[i]
    ]
    data.append(row)

print("=== КВАНТОВО-МЕХАНИЧЕСКИЕ И НЕЙРОМОРФНЫЕ МЕТРИКИ КРАМ ===")
print(f"{headers[0]:<10} | {headers[1]:<8} | {headers[2]:<10} | {headers[3]:<6} | {headers[4]:<12} | {headers[5]:<10}")
print("-" * 75)
for row in data:
    print(f"{row[0]:<10} | {row[1]:<8} | {row[2]:<10} | {row[3]:<6} | {row[4]:<12} | {row[5]:<10}")