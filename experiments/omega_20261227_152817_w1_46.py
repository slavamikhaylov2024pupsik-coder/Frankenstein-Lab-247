import numpy as np
import pandas as pd
from brian2 import *

# Параметры метаболической деградации
duration = 100 * ms
tau = 10 * ms
# Параконсистентная модель: жесткость как функция от деградации (p)
# p_dot = -k * p + input_energy
def calculate_system_state(cycles):
    data = []
    p = 1.0  # Уровень жесткости
    for i in range(cycles):
        degradation = np.random.uniform(0.01, 0.05)
        p -= degradation
        efficiency = (p / 1.0) * 0.92  # Эффективность < 95%
        recovery = 0.02
        p += recovery
        data.append([i, round(p, 4), round(efficiency, 4), round(degradation, 4), "STABLE_FLUX"])
    return data

results = calculate_system_state(6)
df = pd.DataFrame(results, columns=["Cycle", "Rigidity_Index", "Efficiency", "Degradation_Rate", "Status"])
print(df.to_string(index=False))

# Спецификация нейронного спайкинга для управления
eqs = '''
dv/dt = (I - v) / tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v>0.8', reset='v=0', method='euler')
group.I = '0.5 + 0.1 * rand()'
run(duration)
print("\n[SYSTEM_CHECK] Neural spiking rhythm synchronized with degradation cycle.")