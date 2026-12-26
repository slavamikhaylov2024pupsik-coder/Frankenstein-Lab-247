import numpy as np
import pandas as pd
from rdkit import Chem
from brian2 import *

# SMILES для активного агента (никотиноидный функциональный фрагмент)
mol = Chem.MolFromSmiles('CN1CCC[C@H]1c2cccnc2')

# Моделирование эффективности самовосстановления системы
def calculate_efficiency(degradation_rate, recovery_rate):
    # Efficiency is 1 - loss ratio (constrained < 95% due to entropy)
    return 100 * (1 - (degradation_rate / (recovery_rate + 0.1)))

data = []
for i in range(1, 7):
    deg = 0.05 * i
    rec = 0.08 * i
    eff = calculate_efficiency(deg, rec)
    data.append([i, deg, rec, round(eff, 2)])

df = pd.DataFrame(data, columns=['Cycle', 'Degradation_Rate', 'Recovery_Rate', 'Efficiency_Percent'])
print(df.to_string(index=False))

# Нейронная модель управления жесткостью (Brian2)
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='exact')
group.I = '0.5 * i'
run(10*ms)