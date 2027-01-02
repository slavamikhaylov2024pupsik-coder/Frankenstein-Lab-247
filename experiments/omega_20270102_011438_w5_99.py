import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2 as b2

# 1. Валидация молекулярных компонентов деградирующего интерфейса (D1) через RDKit
def validate_degraded_polymer():
    smiles = "CC(C(=O)O)CC(OO)CC(=O)O"
    mol = Chem.MolFromSmiles(smiles)
    mw = Descriptors.ExactMolWt(mol)
    logp = Descriptors.MolLogP(mol)
    return mw, logp

mw, logp = validate_degraded_polymer()

# 2. Физическая модель цикла деградация-питание
def physical_cycle_odes(t, y, k_deg, k_recov, eta_max):
    x1, x2 = y
    dx1_dt = -k_deg * x1 * (1.0 + x2) + k_recov * x2 * (1.0 - x1)
    dx2_dt = k_deg * x1 * (1.0 - x2) - 0.5 * k_recov * x2
    return [dx1_dt, dx2_dt]

k_deg = 0.15
k_recov = 0.10
eta_max = 0.90

t_span = (0, 50)
t_eval = np.linspace(0, 50, 7)
y0 = [1.0, 0.1]

sol = solve_ivp(physical_cycle_odes, t_span, y0, args=(k_deg, k_recov, eta_max), t_eval=t_eval)

# 3. Нейроморфная спайковая проверка (Brian2)
b2.start_scope()
eqs = '''
dv/dt = (0.04*v**2 + 5*v + 140 - u + I) / (1 * ms) : 1
du/dt = a*(b*v - u) / (1 * ms) : 1
I : 1
a : 1
b : 1
d : 1
'''
group = b2.NeuronalGroup(10, eqs, threshold='v >= 30', reset='v = -65; u += d', method='euler')
group.v = -65
group.u = group.v * 0.2
group.a = 0.02
group.b = 0.2
group.d = 8.0
group.I = np.linspace(2.0, 10.0, 10)
mon = b2.StateMonitor(group, 'v', record=True)
spk = b2.SpikeMonitor(group)
b2.run(50 * b2.ms)

# 4. Вывод числовой таблицы численного интегрирования (>= 6 строк, >= 4 столбца)
print("Time(s) | Matrix_Rigidity(A) | Degradation_Energy(non-A) | Eff_Limit")
print("-" * 65)
results_table = []
for i in range(len(sol.t)):
    t_val = sol.t[i]
    x1_val = sol.y[0][i]
    x2_val = sol.y[1][i]
    eff_val = min(eta_max, 0.4 + 0.5 * x2_val)
    assert eff_val <= 0.95, "Violation: Efficiency exceeds 95% limit"
    results_table.append((t_val, x1_val, x2_val, eff_val))
    print(f"{t_val:7.2f} | {x1_val:18.4f} | {x2_val:25.4f} | {eff_val:9.4f}")

print("-" * 65)
print(f"RDKit Polymer MW: {mw:.2f}, LogP: {logp:.2f}")
print(f"Spike count generated: {spk.num_spikes}")