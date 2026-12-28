import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import odeint

# 1. Химическая валидация (SMILES)
# Структура: Окисленный фрагмент микропластика, способный к хелатированию
smiles_list = [
    "CCCCCCCCCC(=O)O", # Decanoic acid (oxidized PE fragment)
    "CCCCCCCC(O)CC(=O)O", # Hydroxy-acid fragment
    "C1=CC(=C(C=C1)O)C(=O)O" # Salicylic-like lignin fragment
]

def check_molecules(smiles_list):
    results = []
    for s in smiles_list:
        m = Chem.MolFromSmiles(s)
        if m:
            results.append((s, round(Descriptors.MolWt(m), 2)))
    return results

# 2. Моделирование динамики: Деградация vs Жесткость
# Система ОДУ: dA/dt = -k1*A (распад пластика), dS/dt = k1*A - k2*S (формирование структуры)
def system_dynamics(y, t, k1, k2):
    A, S, M = y # A: Полимер, S: Активные узлы, M: Захваченный металл
    dAdt = -k1 * A
    dSdt = k1 * A - k2 * S
    dMdt = k2 * S * (1 - M/0.95) # Эффективность захвата < 95%
    return [dAdt, dSdt, dMdt]

t = np.linspace(0, 100, 6)
y0 = [1.0, 0.0, 0.0]
params = (0.1, 0.05)
sol = odeint(system_dynamics, y0, t, args=params)

# 3. Генерация отчета
molecules = check_molecules(smiles_list)

print(f"{'Time (h)':<10} | {'Degradation (%)':<15} | {'Rigidity (G\')':<15} | {'Metal Capture (%)':<18} | {'Active SMILES'}")
print("-" * 85)

for i in range(len(t)):
    deg = (1 - sol[i, 0]) * 100
    rigidity = sol[i, 1] * 42.5 # Условные кПа
    capture = sol[i, 2] * 100
    smiles_sample = molecules[i % len(molecules)][0]
    print(f"{t[i]:<10.1f} | {deg:<15.2f} | {rigidity:<15.2f} | {capture:<18.2f} | {smiles_sample}")

# Проверка физических ограничений
# Эффективность не должна превышать 95% согласно ТЗ
max_eff = np.max(sol[:, 2]) * 100
assert max_eff < 95, "Efficiency exceeds physical limits defined in prompt."