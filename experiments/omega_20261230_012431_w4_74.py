import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import AllChem
import brian2 as b2
from scipy.integrate import solve_ivp

# Очистка состояния Brian2
b2.defaultclock.dt = 0.1 * b2.ms
b2.prefs.codegen.target = 'numpy'

def validate_smiles(smiles_str):
    mol = Chem.MolFromSmiles(smiles_str)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles_str}")
    mol = Chem.AddHs(mol)
    AllChem.EmbedMolecule(mol, AllChem.ETKDG())
    return Chem.MolToSmiles(mol)

# Генерация валидного SMILES для каталитического центра платинового кластера с лигандом
pt_cluster_smiles = validate_smiles("[Pt]1[Pt][Pt]1")

# Спайковая нейронная сеть (Brian2) для контроля актуатора
# Параметры LIF нейронов
tau = 10.0 * b2.ms
v_rest = 0.0 * b2.mV
v_reset = 0.0 * b2.mV
v_thresh = 1.0 * b2.mV
R_m = 100.0 * b2.Mohm
I_inj = 1.2 * b2.nA

eqs = '''
dv/dt = (-(v - v_rest) + R_m * I_inj) / tau : volt (unless refractory)
'''

neuron_group = b2.Neurongroup(10, eqs, threshold='v > v_thresh', reset='v = v_reset', refractory=5*b2.ms, method='exact')
neuron_group.v = v_rest

spikemon = b2.SpikeMonitor(neuron_group)
run_duration = 50.0 * b2.ms
b2.run(run_duration)

# Физическое моделирование термодинамики и энергоэффективности
def energy_balance_model(t, y, B_field):
    # y[0]: температура T (K), y[1]: механическая энергия E_mech (J)
    T, E_mech = y
    E_in = 10.0 * B_field # Входящая магнитная энергия
    
    # Нелинейное преобразование энергии (КПД < 85%)
    eta = 0.75 * (1.0 / (1.0 + np.exp(-0.1 * (T - 300.0))))
    dE_mech_dt = eta * E_in - 0.05 * E_mech
    dT_dt = (E_in - dE_mech_dt) / 100.0 - 0.01 * (T - 298.15)
    
    return [dT_dt, dE_mech_dt]

# Численное сканирование магнитного поля (>= 6 строк)
b_fields = np.linspace(0.5, 5.0, 6)
results = []

print("B_Field (T) | Temp (K) | E_In (J) | E_Mech (J) | Efficiency (%) | Catalyst SMILES")
print("-" * 75)

for b in b_fields:
    sol = solve_ivp(energy_balance_model, [0, 1.0], [298.15, 0.0], args=(b,), t_eval=[1.0])
    T_final = sol.y[0][-1]
    E_mech_final = sol.y[1][-1]
    E_in_val = 10.0 * b
    efficiency = (E_mech_final / E_in_val) * 100.0 if E_in_val > 0 else 0.0
    
    # Жесткая проверка закона сохранения энергии
    if E_mech_final > E_in_val:
        raise RuntimeError("Violation of energy conservation: E_out > E_in")
    if efficiency >= 95.0:
        raise RuntimeError("Efficiency exceeds 95% threshold")
        
    results.append((b, T_final, E_in_val, E_mech_final, efficiency))
    print(f"{b:11.2f} | {T_final:8.2f} | {E_in_val:8.2f} | {E_mech_final:10.2f} | {efficiency:14.2f} | {pt_cluster_smiles}")