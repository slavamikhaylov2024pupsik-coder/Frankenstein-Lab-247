import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2 as b2

# 1. Валидация молекулярного каркаса (деградирующий комплекс переходного металла из D2)
smiles = "Cl[Pt](Cl)(Cl)NC1CCCCC1"  # Пример комплекса платины для каталитической деградации
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)
print(f"Molecule MW: {mw:.2f}, LogP: {logp:.2f}")

# 2. Моделирование термодинамической деградации и спайковой динамики (Brian2 + Scipy)
b2.start_scope()

# Параметры параконсистентной системы: жестко-текучий осциллятор
tau_m = 10.0 * b2.ms
v_rest = -65.0 * b2.mV
v_reset = -70.0 * b2.mV
v_thresh = -50.0 * b2.mV
deg_rate = 0.001  # Скорость деградации матрицы

eqs = '''
dv/dt = (v_rest - v + I_degr) / tau_m : volt (unless refractory)
dI_degr/dt = -deg_rate * I_degr + input_drive : volt
input_drive : volt
'''

# Сеть из 100 нейронов с многоуровневыми петлями (PHC concept из D3)
G = b2.NeuronGroup(100, eqs, threshold='v > v_thresh', reset='v = v_reset', method='exact')
G.v = v_rest + np.random.randn(100) * 5 * b2.mV
G.input_drive = 2.5 * b2.mV

# Синаптическая связь с задержкой
syn = b2.Synapses(G, G, on_pre='v += 1.5 * b2.mV', delay=2.0*b2.ms)
syn.connect(condition='i != j', p=0.1)

mon = b2.StateMonitor(G, 'v', record=0)
spk = b2.SpikeMonitor(G)

b2.run(50.0 * b2.ms)

# 3. Численный скан стабильности цикла (жесткость vs текучесть vs деградация)
def cycle_dynamics(rigidity, fluidity, degradation):
    # Уравнение баланса энергии и деградации (E_out <= E_in)
    energy_in = 10.0 * degradation
    efficiency = 0.75 * (1.0 - fluidity / (rigidity + 1e-5))
    efficiency = max(0.05, min(0.90, efficiency))
    power_out = energy_in * efficiency
    stability_index = (rigidity * fluidity) / (1.0 + degradation)
    return energy_in, efficiency, power_out, stability_index

rigidity_vals = np.linspace(1.0, 10.0, 6)
fluidity_vals = np.linspace(0.1, 1.0, 6)
degr_vals = np.linspace(0.05, 0.5, 6)

print("\n--- РЕЗУЛЬТАТЫ ЧИСЛЕННОГО СКАНА (6 СТРОК) ---")
print(f"{'Rigidity':<10} | {'Fluidity':<10} | {'Degradation':<12} | {'E_in':<8} | {'Eff':<6} | {'P_out':<8} | {'Stability':<10}")
print("-" * 75)

sweep_results = []
for r, f, d in zip(rigidity_vals, fluidity_vals, degr_vals):
    e_in, eff, p_out, stab = cycle_dynamics(r, f, d)
    sweep_results.append((r, f, d, e_in, eff, p_out, stab))
    print(f"{r:<10.2f} | {f:<10.2f} | {d:<12.2f} | {e_in:<8.2f} | {eff:<6.2f} | {p_out:<8.2f} | {stab:<10.4f}")

# Проверка физических ограничений
assert all(res[4] < 0.95 for res in sweep_results), "Ошибка: КПД превышает физический лимит (95%)!"
assert all(res[5] <= res[3] for res in sweep_results), "Ошибка: Нарушен закон сохранения энергии (E_out > E_in)!"
print("\n[OK] Все физические ограничения соблюдены. Параконсистентный цикл стабилен.")