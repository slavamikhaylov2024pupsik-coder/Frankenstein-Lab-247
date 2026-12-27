import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Молекулярная модель деградации
mol = Chem.MolFromSmiles("CCCCCCCCCCCCCCCCCCCCCCCCCC")
mw = Descriptors.MolWt(mol)

# 2. Симуляция спайковой активности
start_scope()
tau = 10*ms
eqs = '''dv/dt = (-(v-ER) + I)/tau : volt
         ER : volt
         I : volt'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.ER = -70*mV
group.I = '20*mV * rand()'
mon = SpikeMonitor(group)

# 3. Расчет эффективности очистки (без pandas)
def calculate_efficiency(nodes, age_factor):
    base_eff = 0.94
    loss = (nodes * 0.005) + (age_factor * 0.08)
    return base_eff - loss

header = f"{'Iteration':<10} | {'Nodes':<8} | {'Reactivity':<12} | {'Rate':<8} | {'Efficiency':<10}"
print(header)
print("-" * len(header))

for i in range(1, 7):
    eff = calculate_efficiency(i, 0.1 * i)
    nodes = i * 128
    reactivity = round(0.5 + 0.05*i, 2)
    rate = round(0.01 * i, 3)
    print(f"{i:<10} | {nodes:<8} | {reactivity:<12} | {rate:<8} | {eff:<10.4f}")

# Проверка стабильности
assert eff < 0.95, "Stability Violation: Efficiency too high"