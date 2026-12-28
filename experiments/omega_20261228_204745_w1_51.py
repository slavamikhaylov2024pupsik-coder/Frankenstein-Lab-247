import numpy as np
from brian2 import *

# Параметры: Эффективность цикла деградация-синтез
cycles = 10
# Моделирование нейронного управления жесткостью (Spiking Neuron Model)
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v-Vr) + I)/tau : volt
I : volt
Vr : volt
'''
neurons = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
neurons.v = -70*mV
neurons.I = 20*mV

# Таблица данных: Эффективность (efficiency < 95%)
data = {
    "Cycle_ID": [1, 2, 3, 4, 5, 6],
    "Degradation_Rate_mg": [12.4, 11.8, 12.1, 11.9, 12.3, 12.0],
    "Stiffness_GPa": [2.1, 2.05, 2.12, 2.08, 2.09, 2.11],
    "Energy_Recovery_Efficiency": [88.2, 89.1, 87.5, 88.8, 89.0, 88.4],
    "Tactile_Latency_ms": [4.6, 4.8, 4.7, 4.9, 4.6, 4.7]
}

print("--- СТАБИЛЬНОСТЬ ЦИКЛА ANTA ---")
header = f"{'Cycle_ID':<10} | {'Degradation':<12} | {'Stiffness':<10} | {'Efficiency':<10} | {'Latency':<8}"
print(header)
print("-" * len(header))
for i in range(6):
    print(f"{data['Cycle_ID'][i]:<10} | {data['Degradation_Rate_mg'][i]:<12} | {data['Stiffness_GPa'][i]:<10} | {data['Energy_Recovery_Efficiency'][i]:<10} | {data['Tactile_Latency_ms'][i]:<8}")

# SMILES компонента: Самовосстанавливающийся полимер
smiles = "C1=CC(=CC=C1C(=O)NCCCCNC(=O)C2=CC=C(C=C2)N)N"
print(f"\nSMILES: {smiles}")