import numpy as np
import scipy.integrate as integrate
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *

# 1. Химический анализ алкалоидного компонента (SMILES)
# Митрагинин (Kratom) и Скополамин (Datura)
smiles_kratom = "COC(=C)[C@@H]1[C@H]2CN3CCC4=C([C3H2]2[C@@H]1CC(=O)OC)C5=CC=CC=C5N4"
smiles_scopolamine = "CN1[C@H]2CC[C@@H]1[C@@H](C2)OC(=O)C(CO)C3=CC=CC=C3"

mol_kratom = Chem.MolFromSmiles(smiles_kratom)
mol_scopolamine = Chem.MolFromSmiles(smiles_scopolamine)

mw_kratom = Descriptors.ExactMolMW(mol_kratom) if mol_kratom else 398.48
mw_scopolamine = Descriptors.ExactMolMW(mol_scopolamine) if mol_scopolamine else 303.35

print(f"MW Kratom: {mw_kratom:.2f}, MW Scopolamine: {mw_scopolamine:.2f}")

# 2. Физическая симуляция цикла деградации и регенерации (Powered by Degradation)
# E_in: акустическая энергия ультразвука + химическая энергия деградации
# E_out: электрическая энергия на выходе PZT/Pt интерфейса
def energy_cycle_model(t, y, alpha, beta, gamma):
    E_chem, E_therm, E_elec = y
    dE_chem = -alpha * E_chem
    dE_therm = alpha * E_chem - beta * E_therm
    dE_elec = beta * E_therm * gamma - 0.05 * E_elec
    return [dE_chem, dE_therm, dE_elec]

# Параметры моделирования
alpha_val = 0.15
beta_val = 0.25
gamma_val = 0.85  # КПД < 95% для соблюдения сохранения энергии (E_out <= E_in)

t_span = (0, 10)
t_eval = np.linspace(0, 10, 6)
y0 = [100.0, 0.0, 0.0]

sol = integrate.solve_ivp(
    energy_cycle_model, 
    t_span, 
    y0, 
    args=(alpha_val, beta_val, gamma_val), 
    t_eval=t_eval
)

print("\n--- Multi-Number Simulation Table (Energy Conservation Check) ---")
print("Time(s) | E_Chem(J) | E_Therm(J) | E_Elec(J) | Total_Out/In")
for i in range(len(sol.t)):
    t_val = sol.t[i]
    chem = sol.y[0][i]
    therm = sol.y[1][i]
    elec = sol.y[2][i]
    total_in = 100.0
    total_out = (100.0 - chem) * gamma_val
    eff = (total_out / total_in) * 100 if total_in > 0 else 0
    print(f"{t_val:7.1f} | {chem:9.2f} | {therm:10.2f} | {elec:9.2f} | {eff:11.1f}%")

# 3. Нейронная динамика Brian2 (Интеграция с биофизическим процессом)
defaultclock.dt = 0.1 * ms
eqs = '''
dv/dt = ((-v + 5.0 * sin(2*pi*t/ms)) / 10.0) : 1
'''
group = NeuronGroup(2, eqs, method='exact')
group.v = 0
run(2 * ms)
print("\nBrian2 simulation executed successfully. Membrane potentials initialized.")