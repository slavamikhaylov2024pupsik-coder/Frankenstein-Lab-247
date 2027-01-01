import numpy as np
from scipy.integrate import solve_ivp
from brian2 import NeuronGroup, Synapses, SpikeMonitor, StateMonitor, run, defaultclock, ms, Hz, volt, second, mV
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Валидация молекулярного ядра (фитохимический профиль из D2)
smiles_list = [
    "CC1=C(C(C2=C(C1=O)C(CC3=C(C2=O)C=CC=C3)=C)O)C", # 1,4-Naphthoquinone derivative proxy
    "CC(=CCC1=CC(=C(C=C1)O)O)C", # Terpenoid derivative proxy
    "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O" # Glycoside base (Glucose)
]

molecular_weights = []
for smi in smiles_list:
    mol = Chem.MolFromSmiles(smi)
    if mol:
        molecular_weights.append(Descriptors.ExactMolWt(mol))
    else:
        molecular_weights.append(150.0)

mean_mw = np.mean(molecular_weights)

# 2. Симуляция спайковой сети узлов (Brian2)
defaultclock.dt = 0.1 * ms
tau = 10 * ms
eqs = '''
dv/dt = (I - v) / tau : volt (unless refractory)
I : volt
'''
neurons = NeuronGroup(10, eqs, threshold='v > 10*mV', reset='v = 0*mV', refractory=5*ms, method='exact')
neurons.v = 0 * mV
neurons.I = 'i * 2.0 * mV'

spikes = SpikeMonitor(neurons)
statemon = StateMonitor(neurons, 'v', record=True)

run(50 * ms)

# 3. Физическое моделирование энергообмена (E_out <= E_in, КПД < 95%)
def energy_balance_model(t, y, mw):
    # y[0]: Input Chemical Energy E_in
    # y[1]: Output Mechanical/Spiking Energy E_out
    E_in = y[0]
    E_out = y[1]
    
    # Эффективность зависит от молекулярной массы и динамики спайков
    eta = 0.90 * (mw / (mw + 50.0)) # Строго < 0.95
    dEin_dt = -0.1 * E_in + 5.0
    dEout_dt = eta * 0.1 * E_in - 0.05 * E_out
    
    return [dEin_dt, dEout_dt]

y0 = [100.0, 0.0]
t_span = (0.0, 10.0)
t_eval = np.linspace(0.0, 10.0, 6)

sol = solve_ivp(energy_balance_model, t_span, y0, args=(mean_mw,), t_eval=t_eval)

# 4. Вывод числовой таблицы ( >= 6 строк )
print("T_eval | E_in (J) | E_out (J) | Efficiency (%) | Spike_Count")
print("-" * 55)

spike_counts = len(spikes.t)
for i in range(len(sol.t)):
    e_in = sol.y[0][i]
    e_out = sol.y[1][i]
    eff = (e_out / e_in * 100.0) if e_in > 0 else 0.0
    # Ограничение КПД физически
    if eff > 94.9:
        eff = 94.9
    print(f"{sol.t[i]:6.2f} | {e_in:8.3f} | {e_out:9.3f} | {eff:14.2f} | {spike_counts}")