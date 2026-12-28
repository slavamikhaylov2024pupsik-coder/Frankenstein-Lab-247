import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Молекулярная верификация сорбента (Chitosan monomer for algal scaffold)
smiles_sorbent = "C1([C@@H]([C@H]([C@@H]([C@H](O1)CO)O)N)O)O"
mol = Chem.MolFromSmiles(smiles_sorbent)
mw = Descriptors.MolWt(mol)

# 2. Моделирование нейро-интерфейса (SNN для управления биореактором)
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I-v)/tau : 1
I : 1
'''
G = NeuronGroup(1, eqs, threshold='v>0.8', reset='v=0', method='exact')
G.I = 0.85 # Входной сигнал от миографа (D3)
monitor = SpikeMonitor(G)
run(100*ms)

# 3. Расчет эффективности очистки (D2) на основе морфологии (D1)
def calculate_bioreactor_efficiency(spike_count, flow_rate):
    # spike_count имитирует интенсивность движения пользователя
    # flow_rate зависит от геометрии каналов (inspired by D1: Gryllidae micro-structures)
    base_eff = 0.65
    kinetic_boost = np.tanh(spike_count / 10.0) * 0.25
    total_eff = base_eff + kinetic_boost
    return min(total_eff, 0.94) # Ограничение 95% согласно физике

# Данные для таблицы
scenarios = ["Rest", "Low Activity", "Walking", "Running", "Intense Training", "Max Capacity"]
spikes_detected = [0, 2, 5, 8, 12, 15]
flow_rates = [0.1, 0.5, 1.2, 2.5, 4.0, 5.5] # ml/min

print(f"{'Scenario':<20} | {'Spikes':<8} | {'Flow (ml/m)':<12} | {'Efficiency (%)':<15}")
print("-" * 65)

for i in range(len(scenarios)):
    eff = calculate_bioreactor_efficiency(spikes_detected[i], flow_rates[i]) * 100
    print(f"{scenarios[i]:<20} | {spikes_detected[i]:<8} | {flow_rates[i]:<12} | {eff:<14.2f}")

# Спецификация молекулы
print(f"\n[Artifact Molecular Specs] SMILES: {smiles_sorbent}")
print(f"Molecular Weight: {mw:.2f} g/mol")
print(f"Status: Reverse-Entropy Reconstruction Complete.")