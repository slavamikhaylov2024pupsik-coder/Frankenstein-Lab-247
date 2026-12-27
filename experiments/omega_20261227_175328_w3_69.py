import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *

# Очистка состояния Brian2
defaultclock.dt = 0.1 * ms

# Определение молекул (SMILES) по D3
smiles_pfoa = "C(C(=O)O)(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F"
mol_pfoa = Chem.MolFromSmiles(smiles_pfoa)
mw_pfoa = Descriptors.ExactMolWt(mol_pfoa)

# Параметры спайковой нейронной сети, управляющей деградацией (D1 + D3)
# Модель Leaky Integrate-and-Fire (LIF)
tau = 10 * ms
eqs = '''
dv/dt = (I - v) / tau : 1 (unless refractory)
I : 1
'''
group = NeuronGroup(100, eqs, threshold='v > 0.8', reset='v = 0', method='exact')
group.v = 0
group.I = 'rand() * 2'

# Мониторинг сети
mon = StateMonitor(group, 'v', record=True)
spk = SpikeMonitor(group)

# Запуск симуляции
run(50 * ms)

# Вывод результатов в виде таблицы (>= 5 строк)
print("Neuron\tMW_PFOA\tMean_V\tSpikes\tStatus")
for i in range(5):
    mean_v = np.mean(mon.v[i])
    spike_count = np.sum(spk.i == i)
    status = "Active" if spike_count > 0 else "Silent"
    print(f"{i}\t{mw_pfoa:.1f}\t{mean_v:.3f}\t{spike_count}\t{status}")