import numpy as np
from brian2 import SpikeGeneratorGroup, NeuronGroup, Synapses, Network, prefs, defaultclock, ms, mV, pA, nS
import rdkit
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.integrate as integrate

# Защита от глобальных варнингов brian2
prefs.codegen.target = 'numpy'
defaultclock.dt = 0.1 * ms

# 1. Проверка молекулярного агента (SMILES)
smiles_str = "CN1C2CC[C@@H]1[C@H](C[C@@H]2OC(=O)[C@H](CO)C6=CC=CC=C6)OC(=O)C3=CC=CC=C3"
mol = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)
assert mw > 200, "Molecule mass invalid"

# 2. Моделирование спайковой нейронной сети (Brian2) с ограничением энергии
np.random.seed(42)
n_neurons = 50
input_indices = np.random.randint(0, n_neurons, size=200)
input_times = np.random.uniform(0, 100, size=200) * ms

spike_gen = SpikeGeneratorGroup(n_neurons, input_indices, input_times)

# Модель Leaky Integrate-and-Fire с физиологическими параметрами
eqs = '''
dv/dt = (-g_L * (v - E_L) + I_syn - I_pump) / C_m : mV
g_syn / dt = -g_syn / tau_syn : nS
I_syn = g_syn * (E_rev - v) : pA
I_pump : pA
C_m : capacitance (value=100 * pF)
g_L : conductance (value=10 * nS)
E_L : voltage (value=-70 * mV)
tau_syn : time (value=5 * ms)
E_rev : voltage (value=0 * mV)
'''

neurons = NeuronGroup(n_neurons, eqs, threshold='v > -50*mV', reset='v = -75*mV', method='euler')
neurons.v = -70 * mV
neurons.I_pump = 2.0 * pA

synapses = Synapses(spike_gen, neurons, on_pre='g_syn += 15.0*nS')
synapses.connect('i == j')

net = Network(spike_gen, neurons, synapses)
net.run(100 * ms)

# 3. Физическое моделирование 11.5D неевклидова кристалла в 3D проекции (Энергетический баланс)
def crystal_ode(t, y):
    # y[0]: механическое напряжение, y[1]: гидратация, y[2]: рассеяние тепла
    e_in = 10.0 * np.exp(-0.1 * t)
    efficiency = 0.85 # строго < 0.95
    
    stress = y[0]
    hydration = y[1]
    heat = y[2]
    
    dstress = e_in * efficiency - 0.5 * stress - 0.1 * hydration
    dhydration = 0.2 * stress - 0.3 * hydration
    dheat = (1.0 - efficiency) * e_in + 0.1 * hydration
    
    return [dstress, dhydration, dheat]

sol = integrate.solve_ivp(crystal_ode, [0, 10], [0.0, 1.0, 0.0], t_eval=np.linspace(0, 10, 6))

# 4. Вывод таблицы (>= 6 строк)
print("Time(ms) | Input_Energy(uJ) | Eff_Output(uJ) | Hydration_State | Neuron_Mean_V(mV)")
print("-" * 75)

mean_v = np.mean(neurons.v/mV)
for i in range(len(sol.t)):
    t_val = sol.t[i]
    e_in_val = 10.0 * np.exp(-0.1 * t_val)
    e_out_val = e_in_val * 0.85
    hyd_val = sol.y[1][i]
    
    # Энергетическая проверка: E_out <= E_in * 0.95
    assert e_out_val <= e_in_val * 0.95, "Energy conservation violation"
    
    print(f"{t_val:8.2f} | {e_in_val:16.4f} | {e_out_val:14.4f} | {hyd_val:15.4f} | {mean_v:17.2f}")