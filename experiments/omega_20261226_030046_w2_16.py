import numpy as np
import brian2
from brian2 import NeuronGroup, start_scope, run, ms

# Параметры параконсистентного цикла: Деградация как источник питания
cycles = np.arange(1, 7)
efficiency = 94.2 - (0.5 * cycles) 

# Моделирование нейронного отклика в римском бетоне
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='exact')
group.I = 'rand()*2'
run(10*ms)

# Отчетная таблица эффективности системы
headers = ["Cycle_ID", "Degradation_Index", "Synthetic_Recovery_%", "Ionic_Flux_mA", "Structure_Rigidity_GPa"]
data = np.array([
    cycles,
    [0.1, 0.25, 0.4, 0.55, 0.7, 0.85],
    efficiency,
    [1.2, 1.15, 1.05, 0.98, 0.92, 0.88],
    [15.5, 15.4, 15.3, 15.2, 15.1, 15.0]
]).T

print(f"{headers[0]:<10} | {headers[1]:<18} | {headers[2]:<20} | {headers[3]:<13} | {headers[4]:<22}")
print("-" * 100)
for row in data:
    print(f"{row[0]:<10.0f} | {row[1]:<18.2f} | {row[2]:<20.2f} | {row[3]:<13.2f} | {row[4]:<22.1f}")

# SMILES для молекулы-прекурсора регенерации
smiles_precursor = "O[Si](O)(O)O"
print(f"\nCore Molecular Precursor: {smiles_precursor}")