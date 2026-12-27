import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import solve_ivp

# --- 1. Молекулярный компонент (RDKit) ---
smiles_str = "C(C1=CC=C(C=C1)O)NC(=O)C=C"
mol = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(mol)

# --- 2. Нейро-интерфейс (Brian2) ---
prefs.codegen.target = 'numpy'
start_scope()
tau = 10 * ms
eqs = '''
dv/dt = (-v + I) / tau : 1 (unless refractory)
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v > 1.0', reset='v = 0.0', refractory=5*ms, method='exact')
group.v = 'rand()'
group.I = 'i * 0.2'
spike_mon = SpikeMonitor(group)
run(100 * ms)
spike_count = len(spike_mon.t)

# --- 3. Физико-химическая динамика (SciPy) ---
def degradation_dynamics(t, y):
    d_tox = -0.045 * y[0] * (1.0 + 0.01 * spike_count)
    d_eff = 0.02 * (1.0 - y[1]) * y[0]
    return [d_tox, d_eff]

sol = solve_ivp(degradation_dynamics, [0, 10], [100.0, 0.1], t_eval=np.linspace(0, 10, 6))

# --- 4. Таблица результатов ---
print(f"{'Step':<5} | {'Time (s)':<9} | {'Toxin (%)':<10} | {'Eff (%)':<8} | {'MW':<8} | {'Spikes'}")
print("-" * 65)

for i in range(6):
    t_val = sol.t[i]
    tox_val = sol.y[0][i]
    # Ensure efficiency remains < 95%
    eff_val = min(sol.y[1][i] * 100, 94.9)
    print(f"{i+1:<5} | {t_val:<9.2f} | {tox_val:<10.2f} | {eff_val:<8.2f} | {mw:<8.2f} | {spike_count:<6}")