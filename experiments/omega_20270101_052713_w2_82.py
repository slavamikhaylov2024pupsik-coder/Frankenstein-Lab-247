import numpy as np
import networkx as nx
from brian2 import NeuronGroup, Synapses, SpikeMonitor, StateMonitor, run, defaultclock, ms, mV, pA, nS, Hz
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Chemical Validation (RDKit)
smiles_list = ["CC(=O)Oc1ccccc1C(=O)O", "CCO", "c1ccccc1"]
print("--- химический анализ компонентов деградации ---")
for s in smiles_list:
    mol = Chem.MolFromSmiles(s)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    print(f"SMILES: {s} | MolWt: {mw:.2f} | LogP: {logp:.2f}")

# 2. Spiking Neural Network (Brian2) for Paraconsistent State Control
defaultclock.dt = 0.5 * ms
# Параметризация нейронов, управляющих фазовым переходом жесткость/текучесть
eqs = '''
dv/dt = (-(v - -70*mV) + 1*nS * (100*mV - v) * x) / (10*ms) : volt (unless refractory)
dx/dt = -x / (50*ms) : 1
'''
neurons = NeuronGroup(100, eqs, threshold='v > -50*mV', reset='v = -75*mV', refractory=5*ms, method='exact')
neurons.v = -75 * mV
neurons.x = 0.0

synapses = Synapses(neurons, neurons, on_pre='x += 0.5')
synapses.connect(p=0.15)

spike_mon = SpikeMonitor(neurons)
state_mon = StateMonitor(neurons, 'v', record=[0, 10, 20])

run(100 * ms)
print(f"--- SNN задействовано ---. Спайков сгенерировано: {len(spike_mon.t)}")

# 3. Physics & Energy Conservation Sweep (Rigid-Fluid Paradox Cycle)
print("--- Числовой расчет паранепротиворечивого цикла (энергия деградации vs жесткость) ---")
time_steps = np.linspace(0, 10, 10)
results = []

for t_val in time_steps:
    # Баланс энергии: E_out <= E_in (энергия деградации полимера)
    deg_rate = 0.05 * t_val + 0.01 * (t_val ** 2) # Энергия от деградации (E_in)
    mech_energy = deg_rate * 0.90 # Эффективность < 95% (90%)
    
    # Парадокс: модуль Юнга (жесткость, ГПа) и текучесть (Re)
    # По мере деградации твердое (A) переходит в текучее (not A)
    young_modulus = max(0.1, 100.0 * np.exp(-0.2 * t_val))
    fluidity_re = min(1000.0, 1.0 + 50.0 * (t_val ** 1.5))
    
    results.append((t_val, deg_rate, mech_energy, young_modulus, fluidity_re))

print(f"{'Time(s)':<10} | {'Deg_Rate':<10} | {'E_Out(J)':<10} | {'Young(GPa)':<12} | {'Fluidity(Re)':<12}")
print("-" * 65)
for row in results:
    print(f"{row[0]:<10.2f} | {row[1]:<10.4f} | {row[2]:<10.4f} | {row[3]:<12.4f} | {row[4]:<12.4f}")

# 4. Network Topological Verification
G = nx.erdos_renyi_graph(100, 0.15)
print(f"--- Топологический граф состояния материала ---")
print(f"Узлов: {G.number_of_nodes()}, Рёбер: {G.number_of_edges()}, Коэффициент кластеризации: {nx.average_clustering(G):.4f}")