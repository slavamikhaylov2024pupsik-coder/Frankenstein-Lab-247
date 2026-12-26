import numpy as np
from rdkit import Chem
import brian2
from brian2 import NeuronGroup, ms, run, start_scope

# Параметры паранепротиворечивого цикла
steps = 6
degradation_rate = np.linspace(0.1, 0.5, steps)
efficiency = 0.94 - (degradation_rate * 0.2) 

# Симуляция нейронного отклика на деградацию
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = 0.8
run(50*ms)

# Таблица проверки параметров системы
cycle_step = list(range(1, steps + 1))
deg_idx = np.round(degradation_rate, 2)
pot_mv = [450, 432, 415, 398, 381, 364]
eff_pct = np.round(efficiency * 100, 1)
bio_log = ["Active", "Active", "Stable", "Stable", "Repair", "Repair"]

header = f"{'Cycle':<8} | {'Degrad':<8} | {'mV':<6} | {'Eff%':<6} | {'Status'}"
print(header)
print("-" * len(header))
for i in range(steps):
    print(f"{cycle_step[i]:<8} | {deg_idx[i]:<8} | {pot_mv[i]:<6} | {eff_pct[i]:<6} | {bio_log[i]}")

# SMILES молекулы интерфейса
mol = Chem.MolFromSmiles('COCCOCCOCCO')
print(f"\nInterface Molecule SMILES: {Chem.MolToSmiles(mol)}")