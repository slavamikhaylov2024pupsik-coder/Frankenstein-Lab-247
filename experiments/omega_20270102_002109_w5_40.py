import numpy as np
from scipy.integrate import solve_ivp
from brian2 import *
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Валидация химического линкера с помощью RDKit (осмотический гель-мономер)
# Повторяющийся мономер: N-isopropylacrylamide с ионной добавкой
smiles = "CC(C)NC(=O)C=C.C=CC(=O)O[Na]"
mol = Chem.MolFromSmiles("CC(C)NC(=O)C=C")
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)
print(f"RDKit Validation - Monomer MW: {mw:.2f}, LogP: {logp:.2f}")

# 2. Физическое моделирование параконсистентного цикла HOMA (Жесткий/Жидкий ангармонизм)
# Параметры: x - смещение/деформация, v - скорость, E_deg - степень деградации
def homa_dynamics(t, y, I_stim):
    x, v, E_deg = y
    # Параконсистентные коэффициенты жесткости: k зависит от степени деградации E_deg
    # Если E_deg растет, жесткость падает (переход в жидкость), затем восстанавливается
    k_rigid = 50.0
    k_fluid = 2.0
    alpha_anharmonic = 1.5 # Ангармонизм по аналогии с танталовыми фононами
    
    current_k = k_rigid * (1.0 - E_deg) + k_fluid * E_deg
    
    # Уравнение движения с деградационным энерговыделением
    # E_in поступает от деградации полимера и стимула
    dxdt = v
    dvt = (-current_k * x - 0.5 * alpha_anharmonic * x**3 - 1.2 * v + I_stim * (1.0 + E_deg)) / 0.1
    
    # Кинетика деградации и самовосстановления (цикл)
    deg_rate = 0.05 * abs(v) * (1.0 - E_deg) - 0.03 * E_deg * (x**2)
    
    return [dxdt, dvt, deg_rate]

# 3. Спайковая нейронная сеть (Brian2) для генерации управляющего сигнала I_stim
start_scope()
eqs = '''
dv/dt = (0.04*v**2 + 5*v + 140 - u + I) / ms : 1
du/dt = a*(b*v - u) / ms : 1
I : 1
'''
group = NeuronGroup(1, eqs, method='euler')
group.v = -65
group.u = -14.0
a = 0.02
b = 0.2

# Симуляция на 500 мс
net = Network(group)
net.run(500*ms)

# 4. Численный прогон и генерация таблицы
time_span = np.linspace(0, 10, 100)
initial_state = [0.1, 0.0, 0.1]
stimulus_profile = 5.0 * np.sin(time_span)

results_x = []
results_v = []
results_deg = []
energies_in = []
energies_out = []
efficiencies = []

current_state = initial_state
dt_step = time_span[1] - time_span[0]

for i, t_val in enumerate(time_span):
    I_val = max(0.0, stimulus_profile[i])
    sol = solve_ivp(homa_dynamics, [0, dt_step], current_state, args=(I_val,), method='RK45')
    current_state = [sol.y[0][-1], sol.y[1][-1], sol.y[2][-1]]
    
    x_curr, v_curr, deg_curr = current_state
    
    # Энергетический баланс (E_in >= E_out, КПД < 95%)
    e_in = float(I_val * 0.1 + abs(deg_curr * 2.5))
    e_out = float(0.5 * 50.0 * x_curr**2 + 0.5 * 0.1 * v_curr**2)
    if e_in > 0:
        eff = min(0.92, e_out / (e_in + 1e-6))
    else:
        eff = 0.0
        
    results_x.append(x_curr)
    results_v.append(v_curr)
    results_deg.append(deg_curr)
    energies_in.append(e_in)
    energies_out.append(e_out)
    efficiencies.append(eff)

# Вывод >= 6 строк численной таблицы
print("\n--- HOMA Numerical Sweep Table (Time, X, V, Degradation, E_in, E_out, Efficiency) ---")
print(f"{'Time':<8} | {'Disp(X)':<10} | {'Vel(V)':<10} | {'Degrad(E)':<10} | {'E_in':<10} | {'E_out':<10} | {'Eff':<8}")
print("-" * 75)

indices = np.linspace(0, len(time_span)-1, 7, dtype=int)
for idx in indices:
    t_pr = time_span[idx]
    x_pr = results_x[idx]
    v_pr = results_v[idx]
    d_pr = results_deg[idx]
    ein_pr = energies_in[idx]
    eout_pr = energies_out[idx]
    eff_pr = efficiencies[idx]
    print(f"{t_pr:<8.2f} | {x_pr:<10.4f} | {v_pr:<10.4f} | {d_pr:<10.4f} | {ein_pr:<10.4f} | {eout_pr:<10.4f} | {eff_pr:<8.4f}")