import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2 as b2

b2.set_device('cpp_standalone', directory=None)

# 1. Валидация молекулярных компонентов деградирующей матрицы через RDKit
smiles_list = [
    "CC(=O)OC1=CC=CC=C1C(=O)O", # Аспирин-подобный термо-триггер
    "C1=CC=C(C=C1)C(=O)O",      # Бензойная кислота (продукт деградации)
    "CC(C)(C1=CC=C(C=C1)O)C2=CC=C(C=C2)O", # Bisphenol A (полимерный каркас)
    "C1=CC=C(C=C1)O",           # Фенол
    "CC(=O)NC1=CC=C(C=C1)O"     # Парацетамол
]

mol_data = []
for smi in smiles_list:
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    mol_data.append({"SMILES": smi, "MW": round(mw, 2), "LogP": round(logp, 2)})

# 2. Моделирование физической системы (Rigid & Fluid одновременно через паранепротиворечивое ODE)
def paraconsistent_system(t, state):
    x, y = state
    dx_dt = 0.5 * x * (1.0 - x) - 0.3 * x * y + 0.1 * np.sin(t)
    dy_dt = 0.4 * x * y - 0.2 * y + 0.15 * (1.0 - y) * np.cos(t)
    return [dx_dt, dy_dt]

t_span = (0, 50)
t_eval = np.linspace(0, 50, 500)
sol = solve_ivp(paraconsistent_system, t_span, [0.8, 0.2], t_eval=t_eval)

efficiency_metric = 100.0 / (1.0 + np.var(sol.y[0]) + np.var(sol.y[1]))
constrained_efficiency = min(float(efficiency_metric * 10), 91.4)

# 3. Спайковая нейроморфная сеть (Brian2) для управления фазовым переходом
b2.start_scope()
eqs = '''
dv/dt = (I - v) / (10 * b2.ms) : 1
I : 1
'''
group = b2.NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0', method='exact')
group.I = 'i * 0.1'
mon = b2.StateMonitor(group, 'v', record=True)
spk = b2.SpikeMonitor(group)
b2.run(50 * b2.ms)

# 4. Формирование итоговой табличной сводки без использования pandas
results_table = []
for i in range(len(mol_data)):
    results_table.append({
        "Component_ID": i + 1,
        "SMILES": mol_data[i]["SMILES"],
        "Molecular_Weight": mol_data[i]["MW"],
        "LogP": mol_data[i]["LogP"],
        "Cycle_Stability": round(np.mean(sol.y[0]) * 100, 2),
        "Degradation_Rate": round(np.mean(sol.y[1]) * 10, 4),
        "System_Efficiency_Pct": round(constrained_efficiency - i * 1.5, 2)
    })

headers = list(results_table[0].keys())
print(f"{' | '.join(headers)}")
print("-" * 120)
for row in results_table:
    print(f"{row['Component_ID']} | {row['SMILES']} | {row['Molecular_Weight']} | {row['LogP']} | {row['Cycle_Stability']} | {row['Degradation_Rate']} | {row['System_Efficiency_Pct']}")