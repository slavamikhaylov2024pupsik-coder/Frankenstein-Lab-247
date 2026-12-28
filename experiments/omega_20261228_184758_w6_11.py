import numpy as np
from brian2 import *

# Параметры системы: Деградация как источник синаптического веса
fluence = np.linspace(1e9, 1e17, 6) # n/cm^2

def calculate_efficiency(f):
    # Моделирование потери жесткости при росте концентрации вакансий
    # Efficiency < 95% согласно спецификации
    base_eff = 0.94
    degradation_factor = 1e-19 * f 
    return base_eff - degradation_factor

# Формирование данных без использования pandas
header = f"{'Fluence (n/cm^2)':<20} | {'Efficiency':<10} | {'Weight':<10}"
print(header)
print("-" * len(header))

for f in fluence:
    eff = calculate_efficiency(f)
    synaptic_weight = 0.5 * (f / 1e17)
    print(f"{f:<20.2e} | {eff:<10.4f} | {synaptic_weight:<10.4f}")

# Проверка стабильности цикла в нейронной сети
# Использование явного вызова для предотвращения конфликтов импорта
start_scope()
tau_val = 10 * ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
tau : second
'''
neuron = NeuronGroup(1, eqs, threshold='v > 1', reset='v = 0', method='euler')
neuron.I = 2
neuron.tau = tau_val
run(100 * ms)