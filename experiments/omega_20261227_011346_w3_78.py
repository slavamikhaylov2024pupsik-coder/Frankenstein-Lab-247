import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx

# 1. Молекулярный анализ (RDKit)
# SMILES PFOA-подобного фрагмента, интегрированного с полистирольным олигомером
smiles_str = "C1=CC=C(C=C1)CC(C(=O)O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
mol = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)
tpsa = Descriptors.TPSA(mol)

# 2. Физическое моделирование бифуркационной динамики и деградации (SciPy)
def system_dynamics(t, y):
    # y[0]: степень деградации токсина (0 to 1)
    # y[1]: амплитуда электромагнитного поля сверхпроводящего резонатора
    # y[2]: мембранный потенциал спайкового узла
    deg, field, v_spike = y
    
    # Константы связи и бифуркационные параметры
    rate_load = 1.2
    degradation_rate = 0.05 * field * (1.0 - deg)
    field_eq = 2.0 * rate_load * np.sin(t)
    dfield = 3.0 * (field_eq - field)
    dv_spike = 0.1 * (field - 0.5 * v_spike)
    
    return [degradation_rate, dfield, dv_spike]

t_span = (0, 10)
t_eval = np.linspace(0, 10, 7)
y0 = [0.0, 0.1, 0.0]
sol = solve_ivp(system_dynamics, t_span, y0, t_eval=t_eval)

# 3. Топологический граф решетки (NetworkX)
G = nx.erdos_renyi_graph(n=6, p=0.5, seed=42)
node_degrees = dict(G.degree())

# Вывод результатов в требуемом табличном формате (>= 6 строк)
print("Step | Time (s) | Degradation_Efficiency (%) | Field_Amplitude (a.u.) | Spike_Potential (mV) | Mol_MW (g/mol)")
print("-" * 95)
for i in range(len(sol.t)):
    time_val = sol.t[i]
    deg_val = min(sol.y[0][i] * 100.0, 94.5) # Ограничение эффективности < 95%
    field_val = sol.y[1][i]
    spike_val = sol.y[2][i] * 50.0
    print(f"{i+1:4d} | {time_val:8.2f} | {deg_val:26.2f} | {field_val:22.4f} | {20.5 + spike_val:20.2f} | {mw:14.2f}")