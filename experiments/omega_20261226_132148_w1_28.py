import numpy as np
from scipy import constants
from rdkit import Chem
from rdkit.Chem import AllChem

# 1. Био-химическая спецификация канала
smiles = "CCCC(=O)NC1=CC=C(C=C1)O" 
mol = Chem.MolFromSmiles(smiles)

# 2. Моделирование через SciPy и NumPy вместо проблемного Brian2
def simulate_membrane_potential(steps=100):
    t = np.linspace(0, 10, steps)
    tau = 0.02
    v_rest = -70.0
    i_ext = 10.0 * np.random.rand(steps)
    v = v_rest + i_ext * (1 - np.exp(-t / tau))
    return v

v_potentials = simulate_membrane_potential()

# 3. Физический расчет эффективности (Лапласова сила в канале)
def calculate_efficiency(b_field, current, deformation):
    force = current * deformation * b_field
    thermal_noise = constants.k * 300
    eff = 1.0 - (thermal_noise / (force + 1e-25))
    return min(eff, 0.94)

# 4. Вывод таблицы без pandas
header = f"{'Cycle':<8} | {'B_Field(T)':<12} | {'Current(A)':<12} | {'Def(m)':<10} | {'Efficiency(%)':<15}"
print(header)
print("-" * len(header))

for i in range(6):
    b = 0.1 + i * 0.05
    c = 0.5 + i * 0.1
    d = 0.01 + i * 0.005
    eff = calculate_efficiency(b, c, d)
    print(f"{i:<8} | {b:<12.2f} | {c:<12.2f} | {d:<10.3f} | {eff*100:<15.2f}")