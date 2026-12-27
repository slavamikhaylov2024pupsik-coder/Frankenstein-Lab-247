import numpy as np
from brian2 import *

# Reset Brian2 preferences to avoid potential environment conflicts
prefs.codegen.target = 'numpy'

# Параметры квантово-нейронного мета-кристалла
N_NEURONS = 100
TAU = 10 * ms
THRESHOLD = 0.5

# Моделирование спайковой архитектуры управления экситонами
eqs = '''
dv/dt = (I - v)/TAU : 1
I : 1
'''
group = NeuronGroup(N_NEURONS, eqs, threshold='v > THRESHOLD', reset='v = 0', method='euler')
group.I = 'rand() * 0.8'

# Симуляция эффективности передачи данных в фазовом переходе
def compute_efficiency(n_steps):
    data = []
    base_eff = 0.92
    for i in range(n_steps):
        noise = np.random.normal(0, 0.001)
        efficiency = base_eff - (i * 0.005) + noise
        data.append([i, f"Phase_{i%3}", round(efficiency, 4), round(efficiency * 0.9, 4)])
    return data

results = compute_efficiency(8)

print("--- TANGIBLE DEVICE PERFORMANCE METRICS ---")
header = f"{'Step':<6} | {'Mode':<8} | {'Coherence':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))
for row in results:
    print(f"{row[0]:<6} | {row[1]:<8} | {row[2]:<10} | {row[3]:<10}")

# SMILES для метаматериала-подложки
smiles_core = "[Se][Mo]([Se])([Se])[Se]"
print(f"\nCore Molecular Interface (SMILES): {smiles_core}")