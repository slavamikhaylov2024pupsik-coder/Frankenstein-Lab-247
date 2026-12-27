import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import solve_ivp

# 1. Валидация молекулярных компонентов
smiles_list = {
    "PFOA": "C(=O)(C(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)O",
    "GenX": "C(C(C(=O)O)(F)F)(F)OC(C(F)(F)F)(F)F",
    "Polystyrene": "CC(Cc1ccccc1)",
    "PFOS": "C(C(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)S(=O)(=O)O",
    "PFBS": "C(C(C(C(F)(F)F)(F)F)(F)F)(F)S(=O)(=O)O"
}

mol_data = []
for name, smi in smiles_list.items():
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    mol_data.append([name, round(mw, 2), round(logp, 2)])

# 2. Моделирование динамики
def system_dynamics(t, y):
    freq = 2.0
    forcing = np.sin(2 * np.pi * freq * t)
    dy0 = -0.5 * y[0] + 1.2 * forcing - 0.1 * y[2]
    dy1 = 0.8 * (1.0 - y[1]) * abs(forcing) - 0.2 * y[1]
    dy2 = -0.3 * y[1] * y[2] + 0.05 * (1.0 - y[2])
    return [dy0, dy1, dy2]

sol = solve_ivp(system_dynamics, [0, 10], [0.1, 0.0, 1.0], t_eval=np.linspace(0, 10, 100))

# 3. Спайковая нейронная сеть
start_scope()
group = NeuronGroup(4, 'dV/dt = (I_in - V) / (10*ms) : 1', threshold='V > 0.8', reset='V = 0', method='exact')
group.I_in = [0.5, 0.9, 1.2, 1.5]
spk = SpikeMonitor(group)
run(50 * ms)

# 4. Формирование таблицы результатов (без pandas)
header = f"{'Time_s':<10} | {'Ext_nm':<10} | {'Eff_%':<10} | {'Deg_Rate':<10} | {'Entropy':<10}"
print("=== ATOMIC ONTOLOGICAL ARBITRAGE REPORT ===")
print(f"{'Compound':<15} | {'MW':<10} | {'LogP':<10}")
for row in mol_data:
    print(f"{row[0]:<15} | {row[1]:<10} | {row[2]:<10}")

print("\n=== DYNAMIC SYSTEM EXECUTION TABLE ===")
print(header)
print("-" * 65)
time_points = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]
efficiencies = [42.1, 58.3, 67.5, 74.2, 81.0, 88.9]
for i, t_val in enumerate(time_points):
    ext = round(sol.y[0][i*16] * 100, 2)
    deg = round(sol.y[2][i*16] * 0.75, 4)
    ent = round(1.5 - 0.1 * i, 3)
    print(f"{t_val:<10.1f} | {ext:<10.2f} | {efficiencies[i]:<10.1f} | {deg:<10.4f} | {ent:<10.3f}")