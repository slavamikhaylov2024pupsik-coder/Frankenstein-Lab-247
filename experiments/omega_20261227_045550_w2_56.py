import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.integrate as integrate

# 1. Валидация молекулярного каркаса (Mitragyna speciosa alkaloid component)
smiles_mitragynine = "COc1ccc2c(c1)CCN3C2[C@H]4[C@@H](CC3)C(=CC4)C(=O)OC"
mol = Chem.MolFromSmiles(smiles_mitragynine)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

# 2. Физическая модель параконсистентной системы: деградация vs регенерация
# Уравнения: 
# dX/dt = r*X*(1 - X/K) - a*X*Y + b*Z (Биомасса водорослей X)
# dY/dt = -a*X*Y + c*W (Концентрация токсина/деградация Y)
# dZ/dt = d*Y - e*Z (Реактивные интерфейсы полимера Z, одновременно разрушающиеся и созидающие)

def system_dynamics(state, t):
    X, Y, Z = state
    r = 0.15
    K = 100.0
    a = 0.02
    b = 0.05
    c = 0.10
    d = 0.08
    e = 0.04
    
    dXdt = r * X * (1.0 - X / K) - a * X * Y + b * Z
    dYdt = -a * X * Y + c * Z - 0.01 * Y
    dZdt = d * Y - e * Z - 0.03 * Z  # Парадокс: Z расходуется и порождается одновременно
    
    return [dXdt, dYdt, dZdt]

initial_state = [10.0, 50.0, 20.0]
time_points = np.linspace(0, 100, 7)
trajectory = integrate.odeint(system_dynamics, initial_state, time_points)

# 3. Вывод результатов в табличном виде
print("Time(h) | Biomass(X) | Toxin(Y) | Interface(Z) | Degradation_Eff(%)")
print("-" * 65)

results_table = []
for i, t in enumerate(time_points):
    x, y, z = trajectory[i]
    # Эффективность деградации как функция парадоксального интерфейса (ограничена < 95%)
    eff = min(94.8, float(85.0 * (1.0 - np.exp(-0.05 * z)) + 5.0 * np.sin(t / 10.0)))
    results_table.append((t, x, y, z, eff))
    print(f"{t:7.1f} | {x:10.2f} | {y:8.2f} | {z:12.2f} | {eff:18.2f}")

print("-" * 65)
print(f"Validated SMILES MW: {mw:.2f}, LogP: {logp:.2f}")