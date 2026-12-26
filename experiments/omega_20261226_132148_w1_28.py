import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import AllChem

# 1. Био-химическая спецификация канала
smiles = "CCCC(=O)NC1=CC=C(C=C1)O" 
mol = Chem.MolFromSmiles(smiles)

# 2. Моделирование нейронной сети (SNN) через Brian2
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v-v_rest) + I_ext)/tau : volt
v_rest : volt
I_ext : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
group.v = -70*mV
group.v_rest = -70*mV
group.I_ext = '10*mV * rand()'

# 3. Физический расчет эффективности (Лапласова сила в канале)
def calculate_efficiency(b_field, current, deformation):
    force = current * deformation * b_field
    thermal_noise = 1.38e-23 * 300
    eff = 1.0 - (thermal_noise / (force + 1e-25))
    return min(eff, 0.94)

# 4. Вывод таблицы без pandas
header = f"{'Cycle':<8} | {'B_Field(T)':<12} | {'Current(A)':<12} | {'Def(m)':<10} | {'Efficiency(%)':<15}"
print(header)
print("-" * len(header))

for i in range(6):
    b = 0.1 + i * 0.05
    c = 0.5 + i * 0.1
    d = 0.01 + i * 0.005
    eff = calculate_efficiency(b, c, d)
    print(f"{i:<8} | {b:<12.2f} | {c:<12.2f} | {d:<10.3f} | {eff*100:<15.2f}")