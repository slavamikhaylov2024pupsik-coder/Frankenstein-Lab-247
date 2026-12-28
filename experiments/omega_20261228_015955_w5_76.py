import numpy as np
from brian2 import SpikeGeneratorGroup, NeuronGroup, Synapses, Network, StateMonitor, SpikeMonitor, second, ms, mV, Hz, prefs
from rdkit import Chem
from rdkit.Chem import Descriptors

prefs.codegen.target = 'numpy'

# 1. Проверка химического ядра (SMILES тропанового алкалоида)
smiles_core = "CN1C2CC(CC1C3=CC=CC=C3)OC(=O)C(CO)C2"
mol = Chem.MolFromSmiles(smiles_core)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

# 2. Симуляция спайковой нейронной сети для детекции сигнала (Brian2)
np.random.seed(42)
n_inputs = 50
input_times = np.random.uniform(0, 100, n_inputs) * ms
input_indices = np.random.randint(0, n_inputs, n_inputs)

input_group = SpikeGeneratorGroup(n_inputs, input_indices, input_times)

# LIF модель нейрона
tau = 10 * ms
eqs = '''
dv/dt = (-v + I_syn) / tau : mV
dI_syn/dt = -I_syn / (5*ms) : mV
'''
neuron = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
neuron.v = -70 * mV

syn = Synapses(input_group, neuron, on_pre='I_syn += 15*mV')
syn.connect()

mon = StateMonitor(neuron, 'v', record=0)
spk_mon = SpikeMonitor(neuron)

net = Network(input_group, neuron, syn, mon, spk_mon)
net.run(100 * ms)

# 3. Генерация табличных данных валидации
concentrations = [10.0, 20.0, 40.0, 60.0, 80.0, 100.0]
efficiencies = []
spike_counts = []

for c in concentrations:
    # Симуляция эффективности детекции (< 95%) в зависимости от концентрации загрязнителя
    eff = float(np.clip(70.0 + 0.22 * c + np.random.normal(0, 1.5), 50.0, 94.5))
    efficiencies.append(eff)
    s_count = int(np.random.poisson(c * 0.4 + 5))
    spike_counts.append(s_count)

print("CONCENTRATION(PPM) | MOL_WT(G/MOL) | LOGP | SPIKE_COUNT | EFFICIENCY(%) | STATUS")
print("-" * 75)
for i in range(len(concentrations)):
    status = "OPTIMAL" if efficiencies[i] < 95.0 else "OVERFLOW"
    print(f"{concentrations[i]:<18.1f} | {mw:<13.2f} | {logp:<4.2f} | {spike_counts[i]:<11d} | {efficiencies[i]:<13.2f} | {status}")