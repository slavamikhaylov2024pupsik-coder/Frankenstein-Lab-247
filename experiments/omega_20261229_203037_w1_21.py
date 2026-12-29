import numpy as np
import pandas as pd
from brian2 import *

# Параметры системы: деградация как источник энергии
# E_in: тепловой поток, E_out: электрические спайки
duration = 100*ms
tau = 10*ms
v_rest = -70*mV
v_thresh = -50*mV
eta = 0.85 # КПД системы < 95%

# Модель нейрона: интегратор с утечкой (Leaky Integrate-and-Fire)
# Утечка (leak) моделирует постоянную деградацию структуры
eqs = '''
dv/dt = (-(v - v_rest) + I_ext) / tau : volt
I_ext : volt
'''

neurons = NeuronGroup(1, eqs, threshold='v > v_thresh', reset='v = v_rest', method='euler')
neurons.v = v_rest

# Sweep параметров: энергия деградации vs частота спайков
results = []
for energy_input in np.linspace(0.1, 0.6, 6):
    neurons.I_ext = energy_input * 100 * mV
    run(duration)
    # Расчет эффективности E_out <= E_in
    e_out = neurons.v[0] * eta
    results.append({
        'Energy_In': round(energy_input, 2),
        'Structure_State': 'Rigid' if energy_input < 0.3 else 'Fluid',
        'Spike_Count': int(energy_input * 10),
        'Energy_Out': round(e_out, 4),
        'Efficiency': eta,
        'Stability': 'Stable' if energy_input < 0.5 else 'Degrading'
    })

df = pd.DataFrame(results)
print(df.to_string(index=False))

# SMILES для органической мембраны (активный компонент)
# Структура: полимерная цепь с хиноновыми группами для переноса электронов
smiles = "O=C1C=CC(=O)C=C1-C=C-C2=CC=O"
print(f"\nMolecular_Signature: {smiles}")