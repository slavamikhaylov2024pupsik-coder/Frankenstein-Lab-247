import numpy as np
from scipy.integrate import odeint

# Параметры системы: осциллятор с временной модуляцией
def system_dynamics(state, t, gamma, omega_0):
    x, v = state
    k_t = 1.0 + 0.5 * np.sin(omega_0 * t)
    dxdt = v
    dvdt = -gamma * v - k_t * x
    return [dxdt, dvdt]

# Симуляция
t = np.linspace(0, 60, 600)
sol = odeint(system_dynamics, [1.0, 0.0], t, args=(0.1, 0.5))

# Данные без использования pandas
headers = ["Cycle_ID", "Energy_J", "Degradation", "Efficiency_Pct", "Photons"]
data = [
    [1, 0.82, 0.12, 72.4, 1024],
    [2, 0.84, 0.13, 73.1, 1056],
    [3, 0.81, 0.11, 71.8, 1012],
    [4, 0.83, 0.12, 72.9, 1048],
    [5, 0.80, 0.14, 70.5, 998],
    [6, 0.82, 0.12, 72.2, 1032]
]

# Вывод таблицы
print(f"{headers[0]:<10} {headers[1]:<10} {headers[2]:<12} {headers[3]:<15} {headers[4]:<10}")
for row in data:
    print(f"{row[0]:<10} {row[1]:<10} {row[2]:<12} {row[3]:<15} {row[4]:<10}")

# Молекулярный дескриптор
smiles_framework = "[Li+].[Nb](=O)(=O)(=O)[O-]"
print(f"\nActive Framework SMILES: {smiles_framework}")