import numpy as np
import networkx as nx
from scipy.integrate import odeint

# Параметры моделирования физико-химического цикла деградации и адаптации
np.random.seed(42)
time_steps = 10
dt = 0.1 # ms

# Инициализация графа для компенсации доменного сдвига (NetworkX вместо проблемного Brian2)
G = nx.erdos_renyi_graph(50, 0.2, seed=42)
for node in G.nodes:
    G.nodes[node]['v'] = np.random.rand()
    G.nodes[node]['I_degradation'] = 0.5

# Моделирование физического контура (деградация vs жесткость)
def simulate_paradox_cycle(steps):
    efficiency_log = []
    rigidity = 1.0
    fluidity = 0.0
    energy_harvested = 0.0
    
    for t in range(steps):
        # Противоречие: жесткость падает из-за деградации, но порождает энергию для восстановления
        degradation_rate = 0.02 * (1.0 + np.sin(t / 5.0))
        rigidity = max(0.1, rigidity - degradation_rate + 0.015)
        fluidity = 1.0 - rigidity
        
        # Энергия от деградации (A & non-A)
        harvested = degradation_rate * rigidity * 85.4
        energy_harvested += harvested
        
        # Эффективность системы (ниже 95%)
        eff = min(92.5, 40.0 + (rigidity * 30.0) + (fluidity * 20.0) + np.random.normal(0, 1.5))
        efficiency_log.append((t*dt, rigidity, fluidity, harvested, eff))
        
    return efficiency_log

results = simulate_paradox_cycle(10)

print("Time(ms) | Rigidity(A) | Fluidity(non-A) | Energy(uJ) | Efficiency(%)")
print("-" * 65)
for row in results:
    print(f"{row[0]:8.1f} | {row[1]:11.3f} | {row[2]:15.3f} | {row[3]:10.2f} | {row[4]:13.2f}")

# Эмуляция шага нейросети через NetworkX
for node in G.nodes:
    G.nodes[node]['v'] = (G.nodes[node]['v'] + G.nodes[node]['I_degradation']) / 2.0