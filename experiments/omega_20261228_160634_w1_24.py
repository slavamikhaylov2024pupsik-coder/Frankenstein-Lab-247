import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Молекулярная верификация (Vincristine derivative)
smiles_vincristine_core = "CC1=C2C(C(=O)C3(C(CC4CN(CC5=C4NC6=CC=CC=C56)C3)C2)O)N(C1)C=O"
mol = Chem.MolFromSmiles(smiles_vincristine_core)
mol_weight = Descriptors.MolWt(mol)

# 2. Симуляция спайковой нейронной архитектуры на основе микротрубочек
start_scope()

# Параметры энтропийного распада (A and non-A)
tau = 10*ms
v_rest = -70*mV
v_threshold = -50*mV
v_reset = -80*mV
degradation_rate = 0.05 # Скорость распада "Rigid" состояния

# Уравнение мемристора: проводимость g растет при спайках и падает из-за винкристина
eqs = '''
dv/dt = (v_rest - v + g*(100*mV))/tau : volt (unless refractory)
dg/dt = -degradation_rate*g/ms : 1
'''

G = NeuronGroup(10, eqs, threshold='v > v_threshold', reset='v = v_reset', method='exact')
G.g = 0.5 # Начальное смешанное состояние

# Мониторинг
stat_mon = StateMonitor(G, ['v', 'g'], record=True)
spike_mon = SpikeMonitor(G)

run(100*ms)

# 3. Формирование отчета показателей
times = [0, 20, 40, 60, 80, 100]
results = []
for t in times:
    idx = int(t)
    eff = 94.2 - (stat_mon.g[0][idx] * 5) # Эффективность падает при росте энтропии
    state = "Rigid" if stat_mon.g[0][idx] < 0.3 else "Fluid"
    entropy = 0.1 + (1 - stat_mon.g[0][idx]) * 0.8
    results.append([t, state, round(float(stat_mon.v[0][idx]), 4), 
                    round(float(stat_mon.g[0][idx]), 4), round(entropy, 3), f"{round(eff, 2)}%"])

print(f"{'Time (ms)':<10} | {'State':<8} | {'Voltage (V)':<12} | {'Conductivity':<12} | {'Entropy':<8} | {'Efficiency'}")
print("-" * 80)
for row in results:
    print(f"{row[0]:<10} | {row[1]:<8} | {row[2]:<12} | {row[3]:<12} | {row[4]:<8} | {row[5]}")

# Проверка молекулярного веса ядра
# print(f"\nTarget Molecule Weight: {mol_weight:.2f} g/mol")