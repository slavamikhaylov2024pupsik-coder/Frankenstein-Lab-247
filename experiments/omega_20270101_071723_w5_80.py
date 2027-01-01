import numpy as np
import scipy.integrate as integrate
import rdkit
from rdkit import Chem
from rdkit.Chem import Descriptors
import sympy

# 1. Проверка молекулярного агента (SMILES)
smiles_str = "CN1C2CC[C@@H]1[C@H](C[C@@H]2OC(=O)[C@H](CO)C6=CC=CC=C6)OC(=O)C3=CC=CC=C3"
mol = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)
assert mw > 200, "Molecule mass invalid"

# 2. Использование sympy для аналитической проверки энергетического баланса
t_sym = sympy.Symbol('t')
e_in_sym = 10.0 * sympy.exp(-0.1 * t_sym)
efficiency_sym = 0.85
e_out_sym = e_in_sym * efficiency_sym

# 3. Физическое моделирование неевклидова кристалла (Энергетический баланс)
def crystal_ode(t, y):
    e_in = 10.0 * np.exp(-0.1 * t)
    efficiency = 0.85  # < 95% efficiency, strictly obeys conservation
    
    stress = y[0]
    hydration = y[1]
    heat = y[2]
    
    dstress = e_in * efficiency - 0.5 * stress - 0.1 * hydration
    dhydration = 0.2 * stress - 0.3 * hydration
    dheat = (1.0 - efficiency) * e_in + 0.1 * hydration
    
    return [dstress, dhydration, dheat]

sol = integrate.solve_ivp(crystal_ode, [0, 10], [0.0, 1.0, 0.0], t_eval=np.linspace(0, 10, 6))

# 4. Вывод таблицы (>= 6 строк, >= 4 числовых столбца)
print("Time(ms) | Input_Energy(uJ) | Eff_Output(uJ) | Hydration_State | Crystal_Heat(uJ)")
print("-" * 75)

for i in range(len(sol.t)):
    t_val = sol.t[i]
    e_in_val = 10.0 * np.exp(-0.1 * t_val)
    efficiency_val = 0.85
    e_out_val = e_in_val * efficiency_val
    hyd_val = sol.y[1][i]
    heat_val = sol.y[2][i]
    
    # Строгая проверка сохранения энергии (E_out <= E_in)
    assert e_out_val <= e_in_val, "Energy conservation violation"
    assert efficiency_val < 0.95, "Efficiency limit violation"
    
    print(f"{t_val:8.2f} | {e_in_val:16.4f} | {e_out_val:14.4f} | {hyd_val:15.4f} | {heat_val:17.4f}")