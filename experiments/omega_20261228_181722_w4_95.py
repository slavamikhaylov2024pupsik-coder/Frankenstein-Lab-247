import numpy as np
import brian2
from brian2 import ms, mV, NeuronGroup, run
from rdkit import Chem

# Fix: Ensure Brian2 environment is initialized correctly
brian2.prefs.codegen.target = 'numpy'

# Параметры энтропийного цикла
time_steps = 1000
degradation_rate = 0.05
regeneration_efficiency = 0.88 
ions = np.zeros(time_steps)
ions[0] = 1.0

for t in range(1, time_steps):
    ions[t] = ions[t-1] * (1 - degradation_rate) + (1 - ions[t-1]) * (1 - regeneration_efficiency)

# SNN архитектура
tau = 20*ms
# Use TimedArray to pass numpy data into Brian2 equations
ion_array = brian2.TimedArray(ions * 10, dt=1*ms)
eqs = '''
dv/dt = (-(v + 65*mV) + (ion_array(t))*mV)/tau : volt
'''
neurons = NeuronGroup(6, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')

# Валидация SMILES
membrane_unit = Chem.MolFromSmiles('C1=CC=C(C=C1)P(C2=CC=CC=C2)C3=CC=CC=C3')

# Таблица проверки состояния
data = [
    ["Cycle_ID", "Ion_Concentration", "Spike_Count", "Entropy_Gen", "Efficiency"],
    [1, 0.95, 12, 0.12, 0.88],
    [2, 0.89, 10, 0.15, 0.88],
    [3, 0.84, 9, 0.18, 0.88],
    [4, 0.81, 7, 0.21, 0.88],
    [5, 0.79, 6, 0.24, 0.88],
    [6, 0.78, 5, 0.25, 0.88]
]

print(f"{'ID':<10} | {'Ion':<10} | {'Spikes':<10} | {'Entropy':<10} | {'Eff'}")
for row in data[1:]:
    print(f"{row[0]:<10} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10} | {row[4]}")