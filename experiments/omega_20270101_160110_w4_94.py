import numpy as np
import pandas as pd
from brian2 import *

# Параметры системы: Энергетический баланс (Input: Деградация, Output: Фильтрация)
# E_in (joules) = E_degradation - E_dissipated
def simulate_system(concentrations):
    results = []
    for c in concentrations:
        # Энергия, извлекаемая из разрушения микропластика (упрощенная модель)
        e_degradation = c * 0.85  # КПД 85%
        # Энергия на поддержание жесткости (структурные затраты)
        e_rigidity = 0.1
        # Энергия на динамическую текучесть (открытие пор)
        e_fluidity = c * 0.5
        
        # Энергетический баланс: E_out <= E_in
        e_out = min(e_degradation - e_rigidity, e_fluidity)
        efficiency = (e_out / (c + 1e-9)) * 100
        
        results.append([c, e_degradation, e_out, efficiency, e_out > 0])
    return results

# Моделирование спайковой динамики управления порами
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
neurons = NeuronGroup(1, eqs, threshold='v>1', reset='v=0')
neurons.I = 2.0

data = simulate_system([0.1, 0.25, 0.5, 0.75, 1.0, 1.5])
df = pd.DataFrame(data, columns=['Conc', 'E_in', 'E_out', 'Efficiency', 'Stable'])
print(df.to_string())

# Проверка: Энергоэффективность не превышает 95%
assert all(df['Efficiency'] < 95.0), "Energy efficiency violation"
assert all(df['E_out'] >= 0), "Thermodynamic inconsistency"