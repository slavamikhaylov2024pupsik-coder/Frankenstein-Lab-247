import numpy as np
import pandas as pd
from rdkit import Chem
from brian2 import *

# SMILES для сегмента полимера с динамической дисульфидной связью
polymer_smiles = "SSCC(=O)OCC"
mol = Chem.MolFromSmiles(polymer_smiles)

# Параметры физической модели: Цикл распада/синтеза
def cycle_efficiency(temp_c):
    # Упрощенная модель эффективности цикла Карно с потерями на диссипацию
    t_abs = temp_c + 273.15
    base_eff = 1 - (300 / t_abs)
    loss = 0.05 + (temp_c * 0.0002) 
    return (base_eff * (1 - loss)) * 100

temps = np.linspace(350, 500, 6)
effs = [cycle_efficiency(t) for t in temps]
data = {'Temp_K': temps + 273.15, 'Efficiency_Percent': effs}
df = pd.DataFrame(data)

print(df.to_string())

# Нейроморфный триггер для фазового перехода (Spiking Neural Network)
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(1, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
group.I = 1.2
run(50*ms)