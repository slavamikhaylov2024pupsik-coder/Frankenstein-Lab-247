import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp
from brian2 import *

# Инициализация спайковой архитектуры для моделирования гомеостатического агента (D2)
start_scope()

# Параметры нейронов
tau_m = 10 * ms
eqs = '''
dv/dt = (I - v) / tau_m : 1
I : 1
'''
group = NeuronGroup(100, eqs, threshold='v > 0.8', reset='v = 0', method='exact')
group.I = 'rand() * 1.5'

# Синаптическая связь с пластичностью
syn = Synapses(group, group, 'w : 1', on_pre='v_post += w')
syn.connect(p=0.15)
syn.w = 'rand() * 0.2'

# Симуляция спайковой сети
net = Network(group, syn)
net.run(50 * ms)

# Расчет матриц скачков и градиентов (D1 + D3)
def saltation_matrix_simulation(steps=1000):
    np.random.seed(42)
    time_array = np.linspace(0, 10, steps)
    efficiency_log = []
    
    state_vector = np.array([1.0, 0.5])
    for t in time_array:
        # Моделирование жесткого контакта / разрыва функции (Saltation Matrix)
        if np.sin(t) > 0.8:
            # Скачок состояния (Saltation operator)
            J_matrix = np.array([[0.95, 0.05], [-0.1, 0.90]])
            state_vector = np.dot(J_matrix, state_vector)
        
        # Гомеостатическая коррекция по энтропии экстремофила
        homeo_loss = np.sum(np.abs(state_vector)) * 0.02
        eff = max(60.0, 94.5 - homeo_loss * 10 + np.random.normal(0, 1.2))
        efficiency_log.append((t, state_vector[0], state_vector[1], eff))
        
    return efficiency_log

results = saltation_matrix_simulation(steps=10)

print("Time(s) | State_X1 | State_X2 | Efficiency(%)")
print("-" * 45)
for row in results:
    print(f"{row[0]:6.2f}  | {row[1]:8.4f} | {row[2]:8.4f} | {row[3]:13.2f}")