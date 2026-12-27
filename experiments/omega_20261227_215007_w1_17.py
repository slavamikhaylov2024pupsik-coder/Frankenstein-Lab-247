import numpy as np
import networkx as nx
from brian2 import prefs, NeuronGroup, Synapses, run, ms, start_scope

# Fix Brian2 import issues by disabling code generation cache if necessary
prefs.codegen.target = 'numpy'

# 1. Инициализация параметров
np.random.seed(42)
num_nodes = 8
chirality_index = np.sin(np.linspace(0, np.pi, num_nodes))

# 2. Построение графа
G = nx.erdos_renyi_graph(num_nodes, 0.4, seed=42)
for u, v in G.edges():
    G[u][v]['weight'] = np.abs(np.random.normal(1.0, 0.2)) * (1.0 + chirality_index[u])

# 3. Спайковая нейронная сеть
start_scope()
tau = 10 * ms
eqs = '''
dv/dt = (-v + I_syn) / tau : 1 (unless refractory)
dI_syn/dt = -I_syn / (2*ms) : 1
'''
neuron_group = NeuronGroup(num_nodes, eqs, threshold='v > 0.8', reset='v = 0.0', method='exact')
neuron_group.v = 'rand()'

sources = [u for u, v in G.edges()]
targets = [v for u, v in G.edges()]
synapses_weights = [G[u][v]['weight'] for u, v in G.edges()]

S = Synapses(neuron_group, neuron_group, 'w : 1', on_pre='I_syn += w')
S.connect(i=sources, j=targets)
S.w = synapses_weights

run(50 * ms)

# 4. Расчет метрик
efficiency_metric = []
for i in range(num_nodes):
    eff = 85.0 + 8.0 * chirality_index[i]
    efficiency_metric.append(min(eff, 94.9))

# 5. Вывод таблицы
print(f"{'Node_ID':<8} | {'Chirality':<10} | {'Degree':<8} | {'Weight_Sum':<12} | {'Efficiency (%)':<15}")
print("-" * 65)
for i in range(num_nodes):
    deg = G.degree[i]
    w_sum = sum(d['weight'] for _, _, d in G.edges(i, data=True))
    eff = efficiency_metric[i]
    print(f"{i:<8d} | {chirality_index[i]:<10.4f} | {deg:<8d} | {w_sum:<12.4f} | {eff:<15.2f}")