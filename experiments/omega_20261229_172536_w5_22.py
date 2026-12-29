import numpy as np
import pandas as pd
from brian2 import *

# Физические параметры системы: Энергия испарения и Термоэлектрический выход
def calculate_efficiency(evaporation_rate, delta_t):
    # E_out = alpha * delta_T * I (упрощенная модель Зеебека)
    alpha = 0.05  # V/K
    energy_input = evaporation_rate * 2257  # J/g
    energy_output = (alpha * delta_t)**2 / 10 # Ohmic load
    efficiency = (energy_output / energy_input) * 100
    return min(efficiency, 95.0)

# Спецификация нейронной сети (Spiking Neural Homeostasis)
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v-v_rest) + I_ext)/tau : volt
v_rest : volt
I_ext : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
group.v = -70*mV

# Моделирование sweep таблицы
data = []
for temp_grad in np.linspace(2, 12, 6):
    evap = 0.1 * temp_grad
    eff = calculate_efficiency(evap, temp_grad)
    power = (0.5 * temp_grad) * evap
    data.append([temp_grad, evap, eff, power])

df = pd.DataFrame(data, columns=['Delta_T (K)', 'Evap_Rate (g/s)', 'Efficiency (%)', 'Power_Out (W)'])
print(df.to_string(index=False))

# Валидация энергии
assert all(df['Efficiency (%)'] < 95.0), "Violation of thermodynamic constraints"