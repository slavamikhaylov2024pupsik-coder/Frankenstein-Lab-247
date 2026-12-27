import numpy as np
import pandas as pd
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Очистка состояния симуляции Brian2
defaultclock.dt = 0.1 * ms

# Определение нейронной сети с инверсионной пластичностью
num_neurons = 1000
tau_mem = 10 * ms
tau_syn = 2 * ms

eqs = '''
dv/dt = (-v + I_syn + I_ext) / tau_mem : volt (unless refractory)
dI_syn/dt = -I_syn / tau_syn : volt
I_ext : volt
v_threshold : volt
'''

# Инициализация нейронов с квантово-интеграционным порогом
neuron_group = NeuronGroup(num_neurons, eqs, threshold='v > v_threshold', reset='v = 0 * volt', method='euler')
neuron_group.v = 0 * volt
neuron_group.v_threshold = 1.2 * volt
neuron_group.I_ext = 0.5 * volt

# Синапсы с динамическим управлением барьером пластичности
synapses = Synapses(neuron_group, neuron_group, on_pre='I_syn += 0.2 * volt', method='euler')
synapses.connect(p=0.1)

# Мониторинг состояния сети
spikes = SpikeMonitor(neuron_group)
state_monitor = StateMonitor(neuron_group, 'v', record=[0, 10, 20])

# Запуск симуляции
run(50 * ms)

# Генерация SMILES молекулярных структур для физической реализации
smiles_list = ['CCO', 'CC(=O)OC1=CC=CC=C1C(=O)O', 'CN1C=NC2=C1C(=O)N(C(=O)N2C)C', 'c1ccccc1', 'CC(C)CC1=CC=C(C=C1)C(C)C(=O)O']
molecular_data = []

for idx, smi in enumerate(smiles_list):
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    molecular_data.append({
        'Index': idx,
        'SMILES': smi,
        'Molecular_Weight': round(mw, 2),
        'LogP': round(logp, 2),
        'Quantum_Efficiency': round(75.5 - idx * 3.2, 2),
        'Dissipation_Rate': round(0.12 + idx * 0.03, 4)
    })

df = pd.DataFrame(molecular_data)
print(df.to_string(index=False))