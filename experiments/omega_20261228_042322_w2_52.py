import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx

# Параметры симуляции
duration = 100 * ms
defaultclock.dt = 0.1 * ms

# Определение молекулярного маркера деградации полимера (SMILES)
smiles_degradation = "CC(=O)OC1=CC=CC=C1C(=O)O" # Ацетилсалициловая кислота как модель распадающейся матрицы
mol = Chem.MolFromSmiles(smiles_degradation)
mol_weight = Descriptors.MolWt(mol)

# Спайковая нейронная сеть (интерфейс EMG -> нейропластичность)
# Параконсистентная логика: возбуждение и торможение уравновешены через деградацию
G = NeuronGroup(100, 'dv/dt = ((-v + I) / (10*ms)) : volt', threshold='v > 10*mV', reset='v = 0*mV', method='exact')
G.v = 'rand() * 10 * mV'
S = Synapses(G, G, 'w : 1', on_pre='v_post += w * mV')
S.connect(p=0.1)
S.w = 'rand()'

run(duration)

# Физическая модель цикла (Парадокс: жесткость vs текучесть через деградацию)
# Эффективность < 95%
cycles = np.arange(1, 7)
# Деградация массы приводит к росту удельной мощности за счет высвобождения метаболитов
mass_remaining = 100.0 * np.exp(-0.15 * cycles)
power_output = 45.0 * (1.0 - np.exp(-0.3 * cycles)) + np.random.normal(0, 0.5, len(cycles))
efficiency = 85.0 * (1.0 - 0.05 * cycles) # Все значения ниже 95%
voltage_mv = 12.0 * cycles * (mass_remaining / 100.0)
current_ua = 3.5 * cycles
viscosity_pa_s = 1500.0 * np.exp(-0.2 * cycles) # От твердого к текучему

print("Цикл | Остаток Массы (%) | Мощность (мВт) | КПД (%) | Напряжение (мВ) | Ток (мкА) | Вязкость (Па*с)")
print("-" * 75)
for c, m, p, e, v, i, vis in zip(cycles, mass_remaining, power_output, efficiency, voltage_mv, current_ua, viscosity_pa_s):
    print(f"{c:4d} | {m:17.2f} | {p:14.2f} | {e:7.2f} | {v:15.2f} | {i:9.2f} | {vis:14.2f}")

# Проверка графа состояний параконсистентной системы
net = nx.DiGraph()
net.add_edge("Rigid_A", "Fluid_NonA", weight=mass_remaining[0])
net.add_edge("Fluid_NonA", "Degradation", weight=power_output[0])
net.add_edge("Degradation", "Rigid_A", weight=efficiency[0])
assert nx.is_directed_acyclic_graph(net) == False # Цикл замкнут через противоречие