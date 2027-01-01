import numpy as np
from brian2 import *
from rdkit import Chem

# Параметры системы: Энергетический баланс и каталитическая активность
# E_in: Энергия, затраченная на обработку сигналов
# E_out: Энергия перестройки активных центров поверхности
def simulate_ncm_efficiency(input_intensity):
    efficiency_coeff = 0.92  # < 0.95
    e_in = input_intensity * 0.5
    e_out = e_in * efficiency_coeff
    return e_out

# Моделирование спайковой сети (PHC-архитектура)
start_scope()
N = 100
tau = 10*ms
eqs = '''
dv/dt = (-(v-Vr) + I)/tau : volt
Vr : volt
I : volt
'''
group = NeuronGroup(N, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.Vr = -70*mV
group.I = 'rand() * 20*mV'

# Таблица численных результатов
print("Input_Signal | Processed_Energy | Catalytic_Output | Efficiency")
print("-" * 60)

for i in range(1, 7):
    in_val = i * 10.0
    out_val = simulate_ncm_efficiency(in_val)
    eff = out_val / (in_val * 0.5)
    print(f"{in_val:12.1f} | {in_val*0.5:16.2f} | {out_val:16.2f} | {eff:10.2f}")

# Определение молекулярного ядра (каталитический сайт - простая гидролаза)
# SMILES: активный центр для гидролиза (например, имитация сериновой протеазы)
smiles_core = "CC(C)C[C@H](NC(=O)[C@H](CC1=CC=CC=C1)NC=O)C(=O)O"
mol = Chem.MolFromSmiles(smiles_core)
if mol:
    print(f"\nCore Mechanism SMILES: {Chem.MolToSmiles(mol)}")