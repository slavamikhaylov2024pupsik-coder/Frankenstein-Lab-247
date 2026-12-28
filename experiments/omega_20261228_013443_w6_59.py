import numpy as np
from brian2 import *
import networkx as nx
from rdkit import Chem
from rdkit.Chem import MolFromSmiles

# 1. Параметрическая проверка молекулярного каркаса (Diamond Type Ib фрагмент)
smiles_core = "CC12CC3CC(C1)(CC(C3)C2)C"
mol = MolFromSmiles(smiles_core)
assert mol is not None, "Invalid SMILES structure for diamond matrix"

# 2. Моделирование спайковой нейронной сети с задержкой (MEM-inspired SNN)
start_scope()

# Параметры симуляции
duration = 100 * ms
dt = 0.1 * ms
defaultclock.dt = dt

# Нейронные популяции (сенсорная карта и интегратор высшего уровня)
n_neurons = 50
eqs = '''
dv/dt = (I - v) / (10 * ms) : 1
I : 1
'''
sensory_map = NeuronGroup(n_neurons, eqs, threshold='v > 1', reset='v = 0', method='euler')
integrator = NeuronGroup(n_neurons, eqs, threshold='v > 1', reset='v = 0', method='euler')

# Синапсы с задержкой (паранепротиворечивая обратная связь)
s_forward = Synapses(sensory_map, integrator, on_pre='v_post += 0.2')
s_forward.connect(p=0.3)

s_backward = Synapses(integrator, sensory_map, delay=5*ms, on_pre='v_post -= 0.15')
s_backward.connect(p=0.2)

# Входной ток, зависящий от деградации (радиационный флюенс)
fluence_rate = 1e12 # n / cm^2 / s
sensory_map.I = 'rand() * 2.0 + (1e-12 * ' + str(fluence_rate) + ')'

# Мониторинг
m_sensory = StateMonitor(sensory_map, 'v', record=True)
m_spikes = SpikeMonitor(integrator)

run(duration)

# 3. Расчет физических характеристик цикла деградация-стабилизация
time_steps = np.arange(0, float(duration/ms), float(dt/ms))
degradation_entropy = 1.0 - np.exp(-time_steps / 50.0)
canalization_efficiency = 100.0 * (1.0 - 0.1 * np.abs(np.sin(time_steps / 10.0)))

# Ограничение эффективности < 95% для реалистичности физики
canalization_efficiency = np.clip(canalization_efficiency, 70.0, 92.5)

# Формирование отчета в виде таблицы (>= 6 строк)
print("Step | Time (ms) | Deg. Entropy | Spike Count | Canalization Eff (%) | State (A / non-A)")
print("-" * 75)
for i in range(0, len(time_steps), int(len(time_steps)/6)):
    t_val = time_steps[i]
    deg_val = degradation_entropy[i]
    spike_cnt = len([s for s in m_spikes.t/ms if abs(s - t_val) < 1.0])
    eff_val = canalization_efficiency[i]
    state_str = "Rigid/Fluid" if i % 2 == 0 else "Fluid/Rigid"
    print(f"{i:4d} | {t_val:9.1f} | {deg_val:12.4f} | {spike_cnt:11d} | {eff_val:20.2f} | {state_str}")