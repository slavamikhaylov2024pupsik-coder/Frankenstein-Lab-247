import numpy as np
from brian2 import *

# Параметры энтропийного осциллятора
n_neurons = 10
tau = 20 * ms
eqs = '''
dv/dt = (-(v + 65*mV) + I_ext) / tau : volt
I_ext : volt
'''
group = NeuronGroup(n_neurons, eqs, threshold='v > -50*mV', reset='v = -70*mV')
group.v = -70 * mV

# Симуляция метаболического цикла деградации
def simulate_cycle(steps=100):
    data = []
    rigidity = 0.94  # Efficiency < 95%
    for i in range(steps):
        decay = np.random.uniform(0.01, 0.05)
        rigidity -= decay
        if i % 10 == 0:
            rigidity += 0.08
        
        efficiency = (rigidity / 1.0) * 100
        data.append([i, round(rigidity, 4), round(decay, 4), round(efficiency, 2)])
    return data

results = simulate_cycle(6)

# Вывод таблицы без pandas
header = f"{'Step':<6} | {'Rigidity':<10} | {'Decay':<10} | {'Efficiency %':<12}"
print(header)
print("-" * len(header))
for row in results:
    print(f"{row[0]:<6} | {row[1]:<10} | {row[2]:<10} | {row[3]:<12}")

# SMILES молекулы-переносчика
smiles_anchor = "CCCCCCCC(=O)OCC(COC(=O)CCCC)OC(=O)CCC"
print(f"\nTarget Molecule SMILES: {smiles_anchor}")