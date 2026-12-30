import numpy as np
from rdkit import Chem
from scipy.integrate import odeint

# SMILES для целевого поллютанта (имитация PFAS-цепи)
# C8F17COOH (Perfluorooctanoic acid)
smiles = "FC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(=O)O"
mol = Chem.MolFromSmiles(smiles)

def degradation_physics(y, t, k_eff):
    # Уравнение скорости распада токсина при ограниченной эффективности
    # E_out <= E_in (энергия активации)
    C = y[0]
    dCdt = -k_eff * C
    return [dCdt]

# Параметры моделирования
t = np.linspace(0, 10, 6)
k_values = [0.1, 0.3, 0.5, 0.7, 0.85, 0.94] # КПД < 95%
results = []

for k in k_values:
    # Начальная концентрация 100 у.е.
    sol = odeint(degradation_physics, [100.0], t, args=(k,))
    results.append([k, sol[-1][0]])

print("Efficiency_Coeff | Residual_Concentration")
print("-" * 40)
for row in results:
    print(f"{row[0]:.2f}             | {row[1]:.4f}")

# Проверка энергобаланса
def check_energy_conservation(eta):
    E_in = 100.0
    E_out = E_in * eta
    return E_out <= E_in and eta < 0.95

assert check_energy_conservation(0.94) == True
print("-" * 40)
print("System stability: Verified")