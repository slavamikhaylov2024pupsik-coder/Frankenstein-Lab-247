import numpy as np
from brian2 import *

# Reset Brian2 preferences to avoid potential environment conflicts
prefs.codegen.target = 'numpy'

# Параметры нейронной динамики
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(5, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = [0.5, 0.7, 0.8, 0.9, 0.94]

# Симуляция физической эффективности (стабильность цикла)
def simulate_cycle(degradation_rate):
    # Эффективность < 95% согласно условию
    return 0.94 * (1 - np.exp(-degradation_rate))

rates = [0.1, 0.3, 0.5, 0.7, 0.9, 1.2]
results = []
for r in rates:
    eff = simulate_cycle(r)
    results.append((r, round(eff, 4)))

# Вывод таблицы без pandas
print(f"{'Degradation_Rate':<20} | {'System_Efficiency':<20}")
print("-" * 45)
for r, eff in results:
    print(f"{r:<20} | {eff:<20}")

# Химический маркер (SMILES)
smiles_interface = "C(C)C(O)CC(O)CCC=O" 
print(f"\nInterface_Molecule_SMILES: {smiles_interface}")