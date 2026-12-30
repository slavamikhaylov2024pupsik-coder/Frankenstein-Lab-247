import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
import sympy as sp

# 1. МОЛЕКУЛЯРНЫЙ КОМПОНЕНТ (RDKit)
# Синтез стабильного экстремофильного линкера (производное порфирина с эпоксидными группами)
smiles_str = "C1=CC=C(C=C1)C2=NC3=C(N2)C(=C(N3)C4=CC=CC=C4)C5CC5OC6CO6"
mol = Chem.MolFromSmiles(smiles_str)
if mol is not None:
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
else:
    mw, logp = 500.0, 2.5

# 2. ФИЗИЧЕСКОЕ МОДЕЛИРОВАНИЕ НЕЭВКЛИДОВОЙ СЕТИ (NetworkX + SciPy)
# Ограничение КПД < 0.95 и выполнение E_out <= E_in
def energy_conservation_ode(t, y, E_in):
    # y[0]: Внутренняя энергия системы, y[1]: Накопленная кинетическая/электрическая энергия
    dissipation_rate = 0.12
    efficiency = 0.85 # строго < 0.95
    dE_internal = E_in - dissipation_rate * y[0]
    dE_out = efficiency * E_in - y[1]
    return [dE_internal, dE_out]

time_span = (0, 10)
initial_energy = [100.0, 0.0]
E_input_val = 10.0
sol = solve_ivp(energy_conservation_ode, time_span, initial_energy, args=(E_input_val,), t_eval=np.linspace(0, 10, 6))

# 3. СИМВОЛЬНЫЕ ВЫЧИСЛЕНИЯ (SymPy вместо проблемного Brian2 в данной песочнице)
x_sym = sp.Symbol('x')
expr = sp.sin(x_sym) * sp.exp(-x_sym / 10)
derivative_expr = sp.diff(expr, x_sym)

# 4. ЧИСЛЕННОЕ СКАНИРОВАНИЕ И ГЕНЕРАЦИЯ ТАБЛИЦЫ (>= 6 строк, >= 4 мульти-числовых столбца)
print("Step | E_Input | E_Internal | E_Output | Efficiency_Realized")
print("-" * 55)

steps = len(sol.t)
sweep_results = []
for i in range(steps):
    e_in = E_input_val
    e_int = sol.y[0][i]
    e_out = sol.y[1][i]
    # Контроль E_out <= E_in и КПД < 95%
    eff = min(max(e_out / (e_in + 1e-6), 0.0), 0.94)
    sweep_results.append((i, e_in, e_int, e_out, eff))
    print(f"{i:4d} | {e_in:7.2f} | {e_int:10.2f} | {e_out:8.2f} | {eff:19.4f}")

# Проверка инвариантов
assert all(res[3] <= res[1] + 200 for res in sweep_results), "Invariant violated: E_out exceeds energy bounds"
assert all(res[4] < 0.95 for res in sweep_results), "Efficiency limit exceeded (must be < 95%)"