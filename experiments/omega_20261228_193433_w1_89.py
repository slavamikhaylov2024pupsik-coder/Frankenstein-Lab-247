import numpy as np
from brian2 import *

# Параметры цикла деградация-восстановление
def simulate_cycle(steps=100):
    t = np.linspace(0, 10, steps)
    rigidity = 1.0 * np.exp(-0.2 * t) + 0.1 * np.sin(t)
    fluidity = 0.5 * (1 - rigidity)
    efficiency = 0.94 - 0.05 * np.abs(np.sin(t))
    
    # Формирование данных без pandas
    data = np.array([
        np.arange(steps),
        rigidity,
        fluidity,
        0.02 * (1/rigidity),
        efficiency,
        500 * efficiency
    ]).T
    return data

# Генерация и вывод таблицы
data = simulate_cycle(10)
header = f"{'Time':<8} | {'Rigidity':<10} | {'Fluidity':<10} | {'Degradation':<12} | {'Efficiency':<10} | {'Power':<8}"
print(header)
print("-" * len(header))
for row in data[::2]:
    print(f"{row[0]:<8.0f} | {row[1]:<10.4f} | {row[2]:<10.4f} | {row[3]:<12.4f} | {row[4]:<10.4f} | {row[5]:<8.2f}")

# Нейронная архитектура (Spiking Neural Network)
start_scope()
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
tau : second
'''
G = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0', method='euler')
G.tau = [0.1 + 0.05 * i for i in range(10)] * ms
G.I = 'rand()'
run(10*ms)

# SMILES молекулы стабилизатора
smiles = "CC(C(=O)N)CC(S)CC(C(=O)N)"
print(f"\nStabilizer Scaffold SMILES: {smiles}")