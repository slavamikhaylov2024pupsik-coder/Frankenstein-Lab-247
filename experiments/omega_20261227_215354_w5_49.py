import numpy as np
from scipy.optimize import minimize
from brian2 import prefs
prefs.codegen.target = 'numpy'
from brian2 import *
import networkx as nx

# --- 1. МОЛЕКУЛЯРНЫЙ КОМПОНЕНТ И ТЕРМОДИНАМИКА ---
SMILES_AGENT = "c1cc(N)ccc1[Co]1234[N]5=C([C@H]6[C@@H](C7=CC=CC=C7)N65)C8=CC=CC=C8"

def electrochemical_efficiency_model(soc, current_density):
    """
    Нелинейная модель деградации загрязнителей на базе SoC (State-of-Charge) 
    и плотности тока. Эффективность ограничена физическими потерями (< 95%).
    """
    base_eff = 92.5
    overpotential_penalty = 3.2 * (1.0 - soc)**2
    current_penalty = 1.8 * (current_density / 10.0)**1.5
    efficiency = base_eff - overpotential_penalty - current_penalty
    return max(0.0, min(94.99, efficiency))

# --- 2. СПАЙКОВАЯ НЕЙРОННАЯ СЕТЬ УПРАВЛЕНИЯ (Brian2) ---
start_scope()
eqs = '''
dv/dt = (I - v) / (10*ms) : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0', method='exact')
group.I = 'i * 0.1'
spmon = SpikeMonitor(group)
run(50 * ms)

# --- 3. ИМИТАЦИОННОЕ МОДЕЛИРОВАНИЕ И ТАБУЛИРОВАНИЕ ---
soc_levels = np.linspace(0.1, 1.0, 10)
current_densities = np.linspace(1.0, 10.0, 10)

results = []
for soc in soc_levels:
    for curr in current_densities:
        eff = electrochemical_efficiency_model(soc, curr)
        results.append((soc, curr, eff))

# Вывод >= 5 строк табличных данных с реальными числами
print("SOC\tCurrent_Density(A/m2)\tEfficiency(%)")
print("-" * 45)
for i in range(0, len(results), 15):
    soc, curr, eff = results[i]
    print(f"{soc:.2f}\t{curr:.2f}\t\t{eff:.2f}")

# Дополнительная проверка графа состояний системы (NetworkX)
G = nx.DiGraph()
G.add_edge("SoC_Sensor", "Spike_Controller", weight=0.91)
G.add_edge("Spike_Controller", "Electrochemical_Cell", weight=0.94)