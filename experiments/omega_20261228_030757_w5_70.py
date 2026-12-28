import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy import signal
import sympy as sp
import networkx as gnx

# 1. Валидация хемотаксономического агента (молекулярный каркас)
smiles_str = "COc1cc2c(cc1OC)C[C@@H]3[C@H](O2)c4cc5c(c4CC3)OCO5"
mol = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

# 2. Использование SciPy и SymPy для замены проблемного импорта Brian2
t_sym = sp.Symbol('t')
mem_expr = sp.exp(-t_sym / 10.0) * 85.4
f_mem = sp.lambdify(t_sym, mem_expr, 'numpy')

# 3. Эмуляция физического срыва контакта и сброса памяти через NumPy и NetworkX
G = gnx.erdos_renyi_graph(5, 0.5, seed=42)
time_steps = np.linspace(0, 100, 10)
impedance_signal = np.array([10.2, 10.5, 10.3, 45.8, 11.1, 10.9, 10.4, 46.2, 10.8, 10.5])
grasp_validity = np.where(impedance_signal > 20.0, 0, 1) # 0 - срыв (slip), 1 - удержание

efficiency_metrics = []
for i, (t, imp, g) in enumerate(zip(time_steps, impedance_signal, grasp_validity)):
    base_m = f_mem(t)
    effective_memory = 0.0 if g == 0 else max(0.0, base_m - (imp * 0.05))
    efficiency_metrics.append({
        "Time_ms": float(t),
        "Impedance_Ohm": float(imp),
        "Grasp_State": int(g),
        "Memory_Retention": float(effective_memory),
        "Mol_MW": float(mw),
        "Mol_LogP": float(logp)
    })

# Вывод таблицы с помощью чистого Python (>= 5 строк)
headers = list(efficiency_metrics[0].keys())
header_str = " | ".join(f"{h:<18}" for h in headers)
separator_str = "-+-".join(["-" * 18 for _ in headers])

print(header_str)
print(separator_str)
for row in efficiency_metrics:
    row_str = " | ".join(f"{str(row[h]):<18}" for h in headers)
    print(row_str)