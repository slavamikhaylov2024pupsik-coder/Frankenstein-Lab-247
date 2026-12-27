import numpy as np
import brian2
from brian2 import NeuronGroup, ms, mV

# Параметры спайковой нейронной сети
tau = 20*ms
eqs = '''
dv/dt = (-(v-Vr) + I)/tau : volt
Vr : volt
I : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV')
group.Vr = -70*mV
group.I = 10*mV

# Моделирование эффективности цикла без использования pandas
def simulate_cycle(cycles=6):
    data = []
    energy_loss_factor = 0.08
    for i in range(cycles):
        efficiency = (1.0 - energy_loss_factor) * (1 - (i * 0.01))
        rigidity = 100 * efficiency
        fluidity = 100 - rigidity
        data.append([i+1, round(rigidity, 2), round(fluidity, 2), round(efficiency * 100, 2)])
    return data

results = simulate_cycle()

print("--- ТАБЛИЦА СТАБИЛЬНОСТИ ЦИКЛА ---")
print(f"{'Cycle_ID':<10} | {'Rigidity':<10} | {'Fluidity':<10} | {'Efficiency':<10}")
print("-" * 50)
for row in results:
    print(f"{row[0]:<10} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10}")

# Молекулярная структура полимера
smiles_struct = "CC(C)(C1=CC=C(O)C=C1)C2=CC=C(O)C=C2.O=C(Cl)C3=CC=C(C(Cl)=O)C=C3"
print(f"\nSMILES: {smiles_struct}")