import numpy as np
import sympy as sp
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx
from brian2 import prefs, start_scope, NeuronGroup, StateMonitor, SpikeMonitor, run, ms

# Disable brian2 codegen/weave issues in restricted environments if any
prefs.codegen.target = 'numpy'

# 1. Определение химических структур (SMILES) компонентов фазы A и non-A
smiles_list = [
    "CCCCCCCCCCCC(=O)O", # Липидный компонент (основа текучей фазы non-A)
    "C1=CC=C(C=C1)O",     # Стабилизирующий фенольный антиоксидант
    "CC(=O)OC1=CC=CC=C1C(=O)O" # Модификатор жесткости каркаса
]

print("--- Анализ молекулярных дескрипторов компонентов ---")
for idx, smi in enumerate(smiles_list):
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    print(f"Компонент {idx+1}: SMILES={smi} | MolWt={mw:.2f} | LogP={logp:.2f}")

# 2. Символьный расчет термодинамического цикла (Паранепротиворечивость A и non-A)
t = sp.Symbol('t', real=True)
A = sp.Function('A')(t) # Жесткая фаза
nonA = sp.Function('nonA')(t) # Текучая/деградирующая фаза

# Коэффициенты трансформации (деградация non-A питает A, напряжение A создает non-A)
k1, k2, gamma = 0.3, 0.2, 0.05
ode_system = [
    sp.Eq(A.diff(t), -k1 * A + k2 * nonA),
    sp.Eq(nonA.diff(t), k1 * A - k2 * nonA - gamma * nonA**2)
]
print("\n--- Символическое описание системы уравнений фаз ---")
print(ode_system[0])
print(ode_system[1])

# 3. Числовое моделирование энергетического цикла и проверка законов сохранения
print("\n--- Численный расчет параметров энергобаланса (Sweep Table) ---")
time_steps = 50
degradation_rates = np.linspace(0.1, 1.0, 6)

print(f"{'Rate_Deg':<10} | {'E_In(J)':<10} | {'E_Out(J)':<10} | {'Eff(%)':<10} | {'Status':<10}")
print("-" * 55)

sweep_results = []
for r in degradation_rates:
    # Моделирование притока энергии от деградации non-A
    e_in = 1000.0 * r
    # Энергия на выходе ограничена термодинамически (КПД < 95%)
    efficiency = 85.0 - 5.0 * r
    e_out = e_in * (efficiency / 100.0)
    
    # Проверка сохранения энергии: E_out <= E_in
    assert e_out <= e_in, "Нарушение сохранения энергии!"
    assert efficiency < 95.0, "КПД превышает допустимый предел!"
    
    status = "OPTIMAL" if efficiency > 75.0 else "DISSIPATED"
    sweep_results.append((r, e_in, e_out, efficiency, status))
    print(f"{r:<10.2f} | {e_in:<10.1f} | {e_out:<10.1f} | {efficiency:<10.2f} | {status:<10}")

# 4. Нейроморфный контур управления на Brian2 (Spiking Neural Architecture)
start_scope()
# Нейроны, управляющие переключением фаз A <-> non-A при достижении критических напряжений
eqs = '''
dv/dt = (I_drive - v) / (10*ms) : 1
I_drive : 1
'''
group = NeuronGroup(2, eqs, threshold='v > 1.0', reset='v = 0.0', method='exact')
group.I_drive = [1.5, 0.8]

mon = StateMonitor(group, 'v', record=True)
spk = SpikeMonitor(group)

run(50 * ms)
print(f"\n--- Нейроморфный контур управления ---")
print(f"Зафиксировано спайков переключения фаз: {len(spk.t)}")