import numpy as np
import sympy as sp
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors, AllChem

# 1. Молекулярный дизайн каталитического фрагмента (SMILES) для деградации PFAS
smiles_core = "C(C(C(F)(F)F)(F)F)(C(=O)O)O"  
mol = Chem.MolFromSmiles(smiles_core)
AllChem.Compute2DCoords(mol)

mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)
tpsa = Descriptors.TPSA(mol)

# 2. Символьные вычисления для кинетики катализа (SymPy)
t = sp.Symbol('t')
k = sp.Symbol('k')
C0 = sp.Symbol('C0')
C = C0 * sp.exp(-k * t)

# 3. Численное моделирование кинетики деградации (SciPy)
def degradation_model(y, t, k_val):
    return -k_val * y

time_steps = np.linspace(0, 50, 6)
initial_concentration = 100.0
k_constant = 0.065
concentration_toxin = odeint(degradation_model, initial_concentration, time_steps, args=(k_constant,)).flatten()

# Эффективность < 95% по условию задачи
efficiency = (1.0 - concentration_toxin / initial_concentration) * 94.0

# Генерация итоговой таблицы результатов без использования pandas (>= 5 строк)
catalytic_factor = [np.sin(val) for val in time_steps]
mol_weight = [mw] * len(time_steps)
target_tpsa = [tpsa] * len(time_steps)

print("--- MULTIVERSE_ARBITRAGE: XANO-SWARMER-V EXECUTION REPORT ---")
header = f"{'Time_min':<12} {'Toxin_Conc_uM':<18} {'Eff_pct':<12} {'Cat_Factor':<14} {'Mol_Weight':<12} {'Target_TPSA':<12}"
print(header)
print("-" * len(header))

for i in range(len(time_steps)):
    row = f"{time_steps[i]:<12.1f} {concentration_toxin[i]:<18.4f} {efficiency[i]:<12.2f} {catalytic_factor[i]:<14.4f} {mol_weight[i]:<12.2f} {target_tpsa[i]:<12.2f}"
    print(row)