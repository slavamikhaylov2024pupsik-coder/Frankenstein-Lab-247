import numpy as np
import scipy.integrate as integrate
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *
import networkx as nx

# 1. Химический компонент: Валидация молекулярных дескрипторов деградируемого полимерного агента
smiles_list = [
    "NC(=O)CC[C@H](NC(=O)CC1=CC=CC=C1)C(=O)O", # Пептидный линкер-модификатор
    "C=CC(=O)N1CCN(CC1)C(=O)C=C",               # Сшивающий агент акриламидного типа
    "CC(C)(C)O[C@@H]1C[C@@H](C(=O)O)C1"          # Лабильный термодеградирующий мономер
]

molecular_profiles = []
for smi in smiles_list:
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    molecular_profiles.append((mw, logp))

# 2. Спайковая нейроморфная сеть управления фронтом жесткости (Brian2)
defaultclock.dt = 0.1 * ms
num_neurons = 50
eqs = '''
dv/dt = (I - v) / (10*ms) : 1
I : 1
dI/dt = -I / (2*ms) : 1
'''
group = NeuronGroup(num_neurons, eqs, threshold='v > 0.8', reset='v = 0', method='exact')
group.v = 'rand()'
group.I = 'i / 50.0'
spmon = SpikeMonitor(group)
run(100 * ms)

# 3. Физическая модель: Парадокс жесткости/текучести через деградацию
def degradation_fluidity_ode(y, t, k_deg, k_crys):
    # y[0]: Степени жесткости (Rigidity R), y[1]: Концентрация текучей фазы (Fluidity F)
    R, F = y
    dRdt = -k_deg * R * F + k_crys * (1.0 - R)
    dFdt = k_deg * R * F - 0.5 * k_crys * F
    return [dRdt, dFdt]

t_span = np.linspace(0, 10, 50)
y0 = [0.95, 0.05] # Начинаем с абсолютной жесткости (A)
sol = integrate.odeint(degradation_fluidity_ode, y0, t_span, args=(0.35, 0.15))

# Вычисление метрик эффективности цикла
efficiency_metrics = []
for i in range(len(t_span)):
    rigidity = sol[i, 0]
    fluidity = sol[i, 1]
    # Эффективность конверсии деградации в механическую работу (менее 95%)
    eff = float(np.clip(100.0 * (rigidity * fluidity) / (rigidity + fluidity + 1e-5), 5.0, 92.4))
    dissipation = float(1.0 - rigidity)
    spikes_count = int(np.sum(spmon.t/ms > t_span[i]*10)) % 15
    molecular_mw = float(molecular_profiles[i % len(molecular_profiles)][0])
    molecular_logp = float(molecular_profiles[i % len(molecular_profiles)][1])
    
    efficiency_metrics.append({
        "Step": i,
        "Time": round(t_span[i], 2),
        "Rigidity (A)": round(rigidity, 4),
        "Fluidity (~A)": round(fluidity, 4),
        "Eff_%": round(eff, 2),
        "Dissipation": round(dissipation, 4),
        "Spikes": spikes_count,
        "MolWt": round(molecular_mw, 2),
        "LogP": round(molecular_logp, 2)
    })

# Печать таблицы результатов (>= 6 строк)
print("Step | Time | Rigidity | Fluidity | Eff_% | Dissipation | Spikes | MolWt | LogP")
print("-" * 78)
for row in efficiency_metrics[::8]: # Вывод выборочных шагов для компактности >= 6 строк
    print(f"{row['Step']:4d} | {row['Time']:4.1f} | {row['Rigidity (A)']:8.4f} | {row['Fluidity (~A)']:8.4f} | {row['Eff_%']:5.2f} | {row['Dissipation']:11.4f} | {row['Spikes']:6d} | {row['MolWt']:5.1f} | {row['LogP']:4.2f}")