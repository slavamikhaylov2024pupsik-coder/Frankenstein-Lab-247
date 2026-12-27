import numpy as np
import networkx as nx
from scipy.optimize import minimize
from brian2 import *

# 1. Параконсистентное моделирование фазовых циклов (A and non-A)
def objective_cycle(params):
    # params: [rigidity_alpha, degradation_beta]
    # Минимизация отклонения от стабильного цикла деградация-жесткость
    alpha, beta = params
    target_energy_balance = 0.85
    # Физическое ограничение: КПД не может достигать 100% (Efficiency < 95%)
    efficiency = 1.0 / (1.0 + np.exp(-(alpha * beta - 0.5))) * 0.92 
    penalty = (efficiency - target_energy_balance)**2 + max(0, efficiency - 0.95)**2
    return penalty

res = minimize(objective_cycle, [1.2, 0.8], method='Nelder-Mead')
opt_alpha, opt_beta = res.x

# 2. Спайковая нейроморфная регуляция фазовых переходов (Brian2)
start_scope()
defaultclock.dt = 0.1 * ms

# Нейроны, управляющие локальным сжатием (жесткость A) и разжижением (не-A)
eqs = '''
dv/dt = (0.04*v**2 + 5*v + 140 - u + I) / ms : 1
du/dt = a*(b*v - u) / ms : 1
I : 1
a : 1
b : 1
'''
neurons = NeuronGroup(2, eqs, threshold='v >= 30', reset='v = -65', method='euler')
neurons.v = -65
neurons.u = neurons.b * neurons.v
neurons.a = [0.02, 0.1]
neurons.b = [0.2, 0.25]
neurons.I = [15.0, 10.0]

mon = StateMonitor(neurons, 'v', record=True)
run(50 * ms)

# 3. Графовая модель топологии распределения напряжений
G = nx.erdos_renyi_graph(n=6, p=0.6, seed=42)
for u, v_edge in G.edges():
    G[u][v_edge]['weight'] = np.random.uniform(0.1, 0.9)

centrality = nx.degree_centrality(G)

# Генерация табличных данных для отчета
print("Node | Rigidity(A) | Degradation(non-A) | Eff(%) | Centrality | State")
print("----------------------------------------------------------------------")
node_states = ["Rigid_Core", "Fluid_Edge", "Transition", "Degrading", "Regenerating", "Homeostatic"]
table_data = []

for i in range(6):
    rig = float(np.clip(opt_alpha * (i + 1) * 0.15, 0.1, 0.99))
    deg = float(np.clip(opt_beta * (7 - i) * 0.12, 0.05, 0.90))
    eff = float(round((1.0 - abs(rig - deg) * 0.2) * 91.5, 2)) # строго < 95%
    cent = float(round(centrality[i], 3))
    st = node_states[i]
    table_data.append((i, rig, deg, eff, cent, st))
    print(f" {i}   |    {rig:.2f}     |       {deg:.2f}        | {eff:.1f}  |   {cent:.3f}    | {st}")

print("----------------------------------------------------------------------")
print(f"Оптимальные параметры сходимости: alpha={opt_alpha:.3f}, beta={opt_beta:.3f}")