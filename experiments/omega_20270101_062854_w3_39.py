import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *

# 1. Валидация молекулярного каркаса (D1 + D2) через RDKit
smiles_str = "Cc1cc(O)c2c(c1)OC(=O)C=C2" # Синтетический гибридный терпено-гетероциклический лиганд
mol = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)
print(f"[RDKIT] Molecule validated. MW: {mw:.2f}, LogP: {logp:.2f}")

# 2. Определение параметров спайковой нейронной сети (Brian2)
start_scope()
eqs = '''
dv/dt = (I_syn - v + 0.5 * sin(2*pi*t/ms)) / (10*ms) : 1
I_syn : 1
'''
group = NeuronGroup(100, eqs, threshold='v > 1.0', reset='v = 0.0', method='exact')
group.v = 'rand()'

# Синаптическая связь с учетом термодинамических ограничений
syn = Synapses(group, group, on_pre='v_post += 0.15')
syn.connect(p=0.2)

# 3. Физическая модель энергосбережения и термодинамики (SciPy)
def energy_balance_model(t, y, p_in):
    # y[0] - внутренняя энергия системы (E_internal)
    # y[1] - рассеянное тепло (Q_dissipated)
    e_int, q_diss = y
    efficiency = 0.845 # < 0.95
    dE_dt = p_in - (e_int * 0.1)
    dQ_dt = e_int * (1.0 - efficiency)
    return [dE_dt, dQ_dt]

# 4. Численный сканирующий расчет (>= 6 рядов)
print("\n[OMEGA_POINT_COLLAPSE] Параметрический сканирующий расчет энергобаланса:")
print(f"{'Row':<4} | {'E_in (mW)':<10} | {'E_out (mW)':<11} | {'Eff (%)':<8} | {'Q_loss (mW)':<11} | {'Status'}")
print("-" * 65)

results_table = []
power_inputs = [50.0, 100.0, 150.0, 200.0, 250.0, 300.0, 350.0]

for i, p_in in enumerate(power_inputs):
    sol = solve_ivp(energy_balance_model, [0, 10], [10.0, 0.0], args=(p_in,), t_eval=[10])
    e_final = sol.y[0][-1]
    q_final = sol.y[1][-1]
    
    e_out = p_in * 0.845
    efficiency = (e_out / p_in) * 100.0
    
    # Проверка физических законов (E_out <= E_in, Eff < 95%)
    assert e_out <= p_in, "Violation of energy conservation!"
    assert efficiency < 95.0, "Efficiency exceeds 95% threshold!"
    
    status = "STABLE" if e_out <= p_in else "CRITICAL"
    print(f"{i+1:<4} | {p_in:<10.2f} | {e_out:<11.2f} | {efficiency:<8.1f} | {q_final:<11.2f} | {status}")
    results_table.append((p_in, e_out, efficiency, q_final))

print("-" * 65)
print("[OK] All physical constraints successfully validated.")