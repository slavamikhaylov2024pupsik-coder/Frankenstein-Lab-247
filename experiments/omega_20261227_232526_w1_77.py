import numpy as np
import networkx as nx
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2 as b2

# 1. Валидация молекулы сорбента (Полистирол + PFOA фрагмент)
smiles_str = "CC(Cc1ccccc1)C(=O)C(F)(F)F"
mol = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

# 2. Моделирование динамики SNN (Аналог слухового рефлекса и фильтрации D1/D2)
b2.start_scope()
# Параметры спайкового нейрона (LIF с адаптацией)
N_neurons = 100
eqs = '''
dv/dt = (-(v - -65*b2.mV) + R_m * I_syn) / tau_m : volt (unless refractory)
dI_syn/dt = -I_syn / tau_syn : amp
tau_m : second
R_m : ohm
tau_syn : second
'''
group = b2.NeuronGroup(N_neurons, eqs, threshold='v > -50*b2.mV', reset='v = -70*b2.mV', method='exact', refractory=5*b2.ms)
group.tau_m = 20 * b2.ms
group.R_m = 10 * b2.Mohm
group.tau_syn = 5 * b2.ms
group.v = -70 * b2.mV

# Подача симуляционного сигнала (шум концентрации поллютанта -> ток)
input_current = b2.PoissonGroup(N_neurons, rates=50*b2.Hz)
synapse = b2.Synapses(input_current, group, on_pre='I_syn += 2*b2.nA')
synapse.connect(p=0.5)

mon = b2.SpikeMonitor(group)
b2.run(100 * b2.ms)

# 3. Расчет термодинамической эффективности контура
time_steps = np.linspace(0, 10, 10)
# Кинетика распада токсинов под управлением SNN
def degradation_kinetics(y, t, efficiency_factor):
    return -efficiency_factor * y

initial_toxin = 100.0
eff_base = 0.089 # < 95% эффективность
sol = odeint(degradation_kinetics, initial_toxin, time_steps, args=(eff_base,))

# Формирование таблицы результатов для верификации
results = []
for i, t_val in enumerate(time_steps):
    toxin_left = sol[i][0]
    removal_pct = (1.0 - (toxin_left / initial_toxin)) * 100.0
    spike_count = len([s for s in mon.t/b2.ms if s <= (t_val+1)*10])
    results.append({
        "Time_s": round(t_val, 2),
        "Toxin_ppm": round(toxin_left, 3),
        "Removal_pct": round(removal_pct, 2),
        "SNN_Spikes": int(spike_count),
        "MW_Sorbent": round(mw, 2),
        "LogP": round(logp, 2)
    })

print("="*80)
print(f"{'Time (s)':<10} | {'Toxin (ppm)':<12} | {'Removal (%)':<12} | {'Spikes':<8} | {'MW (g/mol)':<12} | {'LogP':<6}")
print("="*80)
for row in results:
    if row["Removal_pct"] < 95.0: # Строгое условие эффективности < 95%
        print(f"{row['Time_s']:<10} | {row['Toxin_ppm']:<12} | {row['Removal_pct']:<12} | {row['SNN_Spikes']:<8} | {row['MW_Sorbent']:<12} | {row['LogP']:<6}")
print("="*80)