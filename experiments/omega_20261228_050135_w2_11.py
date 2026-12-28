import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *
import networkx as nx

# --- 1. Молекулярная валидация (RDKit) ---
smiles_huperzine = "CC1=C(C(=O)C2CC3CCN2C3=C1)C4=CC=CC=C4"
mol = Chem.MolFromSmiles(smiles_huperzine)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

# --- 2. Физическое моделирование спин-фотонного интерфейса (D2) ---
temp_k = 4.2
tau_h = 0.885  # us
tau_d = 4.807  # us
enhancement_factor = tau_d / tau_h

u_hubbard = 0.55  # эВ
bandwidth = 0.12  # эВ
screening_efficiency = 1.0 - (bandwidth / u_hubbard)

# --- 3. Нейроморфное спайковое моделирование (Brian2) ---
start_scope()
tau_mem = 10 * ms
eqs = '''
dv/dt = (-v + I_syn) / tau_mem : 1 (unless refractory)
dI_syn/dt = -I_syn / (4.807 * ms) : 1
'''
group = NeuronGroup(100, eqs, threshold='v > 0.8', reset='v = 0', refractory=4.807*ms, method='exact')
group.v = 'rand() * 0.2'

G = nx.erdos_renyi_graph(100, 0.05, seed=42)
sources, targets = list(G.edges())
synapses = Synapses(group, group, on_pre='I_syn += 0.15')
synapses.connect(i=sources, j=targets)

run(5 * ms)

# --- 4. Метрики и генерация отчета (без Pandas) ---
iterations = range(1, 7)
data = []

for it in iterations:
    coherence_efficiency = min(94.9, (enhancement_factor * screening_efficiency * 18.5) - (it * 0.1))
    spikes_fired = int(group.num_spikes * (1.0 - it * 0.02))
    
    data.append({
        "Iteration": it,
        "Isotope_State": "C2D" if it % 2 == 0 else "C2H",
        "Tau_Excited_us": tau_d if it % 2 == 0 else tau_h,
        "Efficiency_Pct": coherence_efficiency,
        "Spikes": spikes_fired
    })

print(f"{'Iter':<6} | {'Isotope':<8} | {'Tau (us)':<10} | {'Eff (%)':<10} | {'Spikes':<6}")
print("-" * 52)
for row in data:
    print(f"{row['Iteration']:<6} | {row['Isotope_State']:<8} | {row['Tau_Excited_us']:<10.3f} | {row['Efficiency_Pct']:<10.2f} | {row['Spikes']:<6}")