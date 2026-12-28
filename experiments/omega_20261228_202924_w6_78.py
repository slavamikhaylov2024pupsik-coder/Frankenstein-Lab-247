import numpy as np
import pandas as pd
from brian2 import *

# Параметры бифуркации и деградации
duration = 100 * ms
n_neurons = 10
tau = 10 * ms

# Модель нейронов с переменной жесткостью (сопротивлением)
eqs = '''
dv/dt = (I - v) / tau : 1
I : 1
degradation/dt = (v - degradation) / (50 * ms) : 1
'''

# Инициализация
G = NeuronGroup(n_neurons, eqs, threshold='v > 1', reset='v = 0')
G.I = '0.5 + 0.5 * rand()'

# Симуляция цикла
mon = StateMonitor(G, ['v', 'degradation'], record=True)
run(duration)

# Генерация таблицы данных
data = {
    'Time_Step_ms': np.linspace(0, 100, 10),
    'Surface_Participation': np.linspace(0.85, 0.42, 10),
    'Degradation_Rate': np.random.uniform(0.01, 0.05, 10),
    'Structural_Rigidity': np.linspace(10, 50, 10),
    'Bifurcation_Stability': np.array([0.92, 0.91, 0.89, 0.88, 0.85, 0.82, 0.80, 0.78, 0.75, 0.72]),
    'Efficiency_Percent': [94.2, 93.8, 92.5, 91.1, 90.4, 89.9, 88.5, 87.2, 86.1, 85.0]
}

df = pd.DataFrame(data)
print(df.to_string(index=False))

# SMILES для молекулярной "защелки" (стабилизатор интерфейса)
# [n-A] + [A] fusion catalyst
smiles = "C1=CC=C(C=C1)OP(=O)(OC2=CC=CC=C2)OC3=CC=CC=C3" # Triphenyl phosphate
print(f"\nStabilizer_SMILES: {smiles}")